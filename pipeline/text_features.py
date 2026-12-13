
from __future__ import annotations

import gc
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


TEXT_SCORE_COLUMNS = (
    "tfidf_text_cos",
    "emb_cos",
    "cross_encoder_score",
)


@dataclass
class TextFeatureConfig:

    tfidf_max_features: int = 10_000
    tfidf_ngram_range: tuple[int, int] = (1, 2)

    embedding_model_name: str = "intfloat/multilingual-e5-base"
    query_prefix: str = "query: "
    title_prefix: str = "passage: "
    query_batch_size: int = 64
    title_batch_size: int = 512
    title_chunk_size: int = 50_000
    score_chunk_size: int = 20_000

    cross_encoder_model_name: str = "BAAI/bge-reranker-v2-m3"
    cross_encoder_max_length: int = 256
    cross_encoder_batch_size: int = 64
    cross_encoder_chunk_size: int = 10_000

    device: str | None = None
    use_fp16: bool = True
    keep_models: bool = False
    show_progress_bar: bool = True

    def resolve_device(self) -> str:
        import torch

        if self.device:
            if self.device.startswith("cuda") and not torch.cuda.is_available():
                warnings.warn(
                    "CUDA недоступна, текстовые модели будут работать на CPU.",
                    RuntimeWarning,
                )
                return "cpu"
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"


def _as_text_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series("", index=df.index, dtype="object")
    values = df[column]
    return values.where(values.notna(), "").astype(str)


def _valid_text_mask(df: pd.DataFrame) -> np.ndarray:
    if "query" not in df.columns or "title" not in df.columns:
        return np.zeros(len(df), dtype=bool)

    query = _as_text_series(df, "query").str.strip()
    title = _as_text_series(df, "title").str.strip()
    return (query != "").to_numpy() & (title != "").to_numpy()


def _unique_texts(df: pd.DataFrame) -> np.ndarray:
    texts = pd.concat(
        [
            _as_text_series(df, "query"),
            _as_text_series(df, "title"),
        ],
        ignore_index=True,
    )
    texts = texts[texts.str.strip() != ""]
    return texts.unique()


class TfidfCosineScorer:

    def __init__(self, config: TextFeatureConfig):
        self.config = config
        self.vectorizer_: TfidfVectorizer | None = None

    @property
    def is_fitted(self) -> bool:
        return self.vectorizer_ is not None

    def fit(self, df: pd.DataFrame) -> "TfidfCosineScorer":
        texts = _unique_texts(df)
        if len(texts) == 0:
            raise ValueError("Нет непустых query/title для обучения TF-IDF")

        self.vectorizer_ = TfidfVectorizer(
            max_features=self.config.tfidf_max_features,
            ngram_range=self.config.tfidf_ngram_range,
        )
        self.vectorizer_.fit(texts)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.vectorizer_ is None:
            raise RuntimeError(
                "TF-IDF не обучен. Вызови TextFeatureBuilder.fit на train."
            )

        result = np.zeros(len(df), dtype=np.float32)
        valid = _valid_text_mask(df)
        if not valid.any():
            return result

        query = _as_text_series(df, "query")[valid]
        title = _as_text_series(df, "title")[valid]
        query_matrix = self.vectorizer_.transform(query)
        title_matrix = self.vectorizer_.transform(title)
        scores = query_matrix.multiply(title_matrix).sum(axis=1).A1

        result[np.flatnonzero(valid)] = np.asarray(scores, dtype=np.float32)
        return result


class EmbeddingCosineScorer:

    def __init__(self, config: TextFeatureConfig):
        self.config = config
        self._model = None

    def fit(self, df: pd.DataFrame) -> "EmbeddingCosineScorer":
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        result = np.zeros(len(df), dtype=np.float32)
        valid = _valid_text_mask(df)
        if not valid.any():
            return result

        query = _as_text_series(df, "query")
        title = _as_text_series(df, "title")

        query_codes, unique_queries = pd.factorize(query[valid], sort=False)
        title_codes, unique_titles = pd.factorize(title[valid], sort=False)

        model = self._load_model()
        try:
            query_embeddings = self._encode(
                model,
                [self.config.query_prefix + text for text in unique_queries],
                batch_size=self.config.query_batch_size,
            ).astype(np.float16, copy=False)

            valid_scores = np.zeros(len(query_codes), dtype=np.float32)
            title_chunk_size = self.config.title_chunk_size

            for start in range(0, len(unique_titles), title_chunk_size):
                end = min(start + title_chunk_size, len(unique_titles))
                title_embeddings = self._encode(
                    model,
                    [
                        self.config.title_prefix + text
                        for text in unique_titles[start:end]
                    ],
                    batch_size=self.config.title_batch_size,
                ).astype(np.float16, copy=False)

                rows = np.flatnonzero(
                    (title_codes >= start) & (title_codes < end)
                )
                for row_start in range(
                    0,
                    len(rows),
                    self.config.score_chunk_size,
                ):
                    row_end = min(
                        row_start + self.config.score_chunk_size,
                        len(rows),
                    )
                    rows_part = rows[row_start:row_end]
                    query_part = query_embeddings[
                        query_codes[rows_part]
                    ].astype(np.float32, copy=False)
                    title_part = title_embeddings[
                        title_codes[rows_part] - start
                    ].astype(np.float32, copy=False)
                    valid_scores[rows_part] = np.einsum(
                        "ij,ij->i",
                        query_part,
                        title_part,
                    )

                del title_embeddings

            result[np.flatnonzero(valid)] = valid_scores
        finally:
            self._release_model()

        return result


    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Для emb_cos установи sentence-transformers и torch."
            ) from exc

        device = self.config.resolve_device()
        dtype = (
            torch.float16
            if device.startswith("cuda") and self.config.use_fp16
            else torch.float32
        )
        self._model = SentenceTransformer(
            self.config.embedding_model_name,
            device=device,
            model_kwargs={"torch_dtype": dtype},
        )
        self._model.eval()
        return self._model

    def _encode(self, model, texts, batch_size: int) -> np.ndarray:
        try:
            import torch

            context = torch.no_grad()
        except ImportError:
            from contextlib import nullcontext

            context = nullcontext()

        with context:
            embeddings = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=self.config.show_progress_bar,
                convert_to_numpy=True,
            )
        return np.asarray(embeddings, dtype=np.float32)

    def _release_model(self) -> None:
        if self.config.keep_models:
            return
        self.close()

    def close(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class CrossEncoderScorer:

    def __init__(self, config: TextFeatureConfig):
        self.config = config
        self._model = None

    def fit(self, df: pd.DataFrame) -> "CrossEncoderScorer":
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        result = np.zeros(len(df), dtype=np.float32)
        valid = _valid_text_mask(df)
        if not valid.any():
            return result

        query = _as_text_series(df, "query")
        title = _as_text_series(df, "title")

        query_codes, unique_queries = pd.factorize(query[valid], sort=False)
        title_codes, unique_titles = pd.factorize(title[valid], sort=False)

        pair_keys = (
            query_codes.astype(np.int64) * len(unique_titles)
            + title_codes
        )
        pair_codes, _ = pd.factorize(pair_keys, sort=False)
        _, first_rows = np.unique(pair_codes, return_index=True)

        pair_queries = unique_queries[query_codes[first_rows]]
        pair_titles = unique_titles[title_codes[first_rows]]

        model = self._load_model()
        try:
            unique_scores = np.empty(len(first_rows), dtype=np.float32)
            chunk_size = self.config.cross_encoder_chunk_size

            for start in range(0, len(first_rows), chunk_size):
                end = min(start + chunk_size, len(first_rows))
                batch = list(
                    zip(pair_queries[start:end], pair_titles[start:end])
                )
                scores = model.predict(
                    batch,
                    batch_size=self.config.cross_encoder_batch_size,
                    show_progress_bar=self.config.show_progress_bar,
                    convert_to_numpy=True,
                )
                unique_scores[start:end] = np.asarray(scores).reshape(-1)

            result[np.flatnonzero(valid)] = unique_scores[pair_codes]
        finally:
            self._release_model()

        return result

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "Для cross_encoder_score установи sentence-transformers и torch."
            ) from exc

        device = self.config.resolve_device()
        dtype = (
            torch.float16
            if device.startswith("cuda") and self.config.use_fp16
            else torch.float32
        )
        self._model = CrossEncoder(
            self.config.cross_encoder_model_name,
            device=device,
            max_length=self.config.cross_encoder_max_length,
            model_kwargs={"torch_dtype": dtype},
        )
        self._model.eval()
        return self._model

    def _release_model(self) -> None:
        if self.config.keep_models:
            return
        self.close()

    def close(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class TextFeatureBuilder:

    def __init__(
        self,
        config: TextFeatureConfig | None = None,
        use_tfidf: bool = True,
        use_embedding: bool = True,
        use_cross_encoder: bool = True,
    ):
        self.config = config or TextFeatureConfig()
        self._configure_scorers(
            use_tfidf=use_tfidf,
            use_embedding=use_embedding,
            use_cross_encoder=use_cross_encoder,
        )
        self.is_fitted_ = False

    def _configure_scorers(
        self,
        use_tfidf: bool,
        use_embedding: bool,
        use_cross_encoder: bool,
    ) -> None:
        self.use_tfidf = use_tfidf
        self.use_embedding = use_embedding
        self.use_cross_encoder = use_cross_encoder
        self.tfidf_scorer = (
            TfidfCosineScorer(self.config) if use_tfidf else None
        )
        self.embedding_scorer = (
            EmbeddingCosineScorer(self.config) if use_embedding else None
        )
        self.cross_encoder_scorer = (
            CrossEncoderScorer(self.config) if use_cross_encoder else None
        )

    def fit(self, df: pd.DataFrame) -> "TextFeatureBuilder":
        if "query" not in df.columns or "title" not in df.columns:
            raise ValueError("Для обучения текстовых признаков нужны query и title")

        if self.tfidf_scorer is not None:
            self.tfidf_scorer.fit(df)
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Ожидается pandas.DataFrame")

        result = df.copy()
        has_text = "query" in result.columns and "title" in result.columns

        if not has_text:
            for column in TEXT_SCORE_COLUMNS:
                if column not in result.columns:
                    result[column] = np.float32(0.0)
            return result

        if self.tfidf_scorer is not None:
            if not self.tfidf_scorer.is_fitted:
                raise RuntimeError(
                    "TF-IDF не обучен. Вызови TextFeatureBuilder.fit на train."
                )
            result["tfidf_text_cos"] = self.tfidf_scorer.transform(result)
        elif "tfidf_text_cos" not in result.columns:
            result["tfidf_text_cos"] = np.float32(0.0)

        if self.embedding_scorer is not None:
            result["emb_cos"] = self.embedding_scorer.transform(result)
        elif "emb_cos" not in result.columns:
            result["emb_cos"] = np.float32(0.0)

        if self.cross_encoder_scorer is not None:
            result["cross_encoder_score"] = (
                self.cross_encoder_scorer.transform(result)
            )
        elif "cross_encoder_score" not in result.columns:
            result["cross_encoder_score"] = np.float32(0.0)

        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def close(self) -> None:
        if self.embedding_scorer is not None:
            self.embedding_scorer.close()
        if self.cross_encoder_scorer is not None:
            self.cross_encoder_scorer.close()

    def save(self, path: str | Path) -> None:
        payload = {
            "config": asdict(self.config),
            "use_tfidf": self.use_tfidf,
            "use_embedding": self.use_embedding,
            "use_cross_encoder": self.use_cross_encoder,
            "tfidf_vectorizer": (
                None
                if self.tfidf_scorer is None
                else self.tfidf_scorer.vectorizer_
            ),
            "is_fitted": self.is_fitted_,
        }
        joblib.dump(payload, path)

    def load(self, path: str | Path) -> "TextFeatureBuilder":
        payload = joblib.load(path)
        self.config = TextFeatureConfig(**payload["config"])
        self._configure_scorers(
            use_tfidf=payload.get("use_tfidf", True),
            use_embedding=payload.get("use_embedding", True),
            use_cross_encoder=payload.get("use_cross_encoder", True),
        )

        if self.tfidf_scorer is not None:
            self.tfidf_scorer.vectorizer_ = payload["tfidf_vectorizer"]

        self.is_fitted_ = bool(payload.get("is_fitted", True))
        if self.tfidf_scorer is not None:
            self.is_fitted_ = self.is_fitted_ and self.tfidf_scorer.is_fitted
        return self
