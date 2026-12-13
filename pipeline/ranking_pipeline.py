
from __future__ import annotations

import gc

from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

try:
    from .data_splitter import TemporalSplitter3Way
    from .feature_selector import FeatureSelector
    from .feature_transformers import EDAFeatureTransformer
    from .text_features import TextFeatureBuilder
except ImportError:
    from data_splitter import TemporalSplitter3Way
    from feature_selector import FeatureSelector
    from feature_transformers import EDAFeatureTransformer
    from text_features import TextFeatureBuilder


def ndcg_at_k(
    y_true,
    y_score,
    groups,
    item_ids,
    k: int = 10,
) -> float:

    y = np.asarray(y_true, dtype=np.float64)
    scores = np.asarray(y_score, dtype=np.float64)
    groups = np.asarray(groups)
    item_ids = np.asarray(item_ids).astype(str)

    if not (len(y) == len(scores) == len(groups) == len(item_ids)):
        raise ValueError("Все входные массивы должны иметь одинаковую длину.")

    if len(y) == 0:
        return 0.0

    if k < 1:
        raise ValueError("k должно быть положительным.")

    if not np.isin(y, [0, 1, 3]).all():
        raise ValueError("target должен содержать только значения 0, 1, 3.")

    scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)

    group_codes, _ = pd.factorize(groups, sort=False)
    n_groups = int(group_codes.max()) + 1
    group_sizes = np.bincount(group_codes, minlength=n_groups)
    group_starts = np.cumsum(group_sizes) - group_sizes

    order = np.lexsort((item_ids, -scores, group_codes))
    sorted_groups = group_codes[order]
    ranks = np.arange(len(y)) - group_starts[sorted_groups]
    top_mask = ranks < k
    discounts = np.log2(ranks[top_mask] + 2)
    dcg = np.bincount(
        sorted_groups[top_mask],
        weights=y[order][top_mask] / discounts,
        minlength=n_groups,
    )

    ideal_order = np.lexsort((-y, group_codes))
    ideal_groups = group_codes[ideal_order]
    ideal_ranks = np.arange(len(y)) - group_starts[ideal_groups]
    ideal_mask = ideal_ranks < k
    ideal_discounts = np.log2(ideal_ranks[ideal_mask] + 2)
    idcg = np.bincount(
        ideal_groups[ideal_mask],
        weights=y[ideal_order][ideal_mask] / ideal_discounts,
        minlength=n_groups,
    )

    positive_groups = idcg > 0
    if not positive_groups.any():
        return 0.0

    return float((dcg[positive_groups] / idcg[positive_groups]).mean())


def ndcg_from_frame(
    df: pd.DataFrame,
    scores,
    target=None,
    target_col: str = "target",
    group_col: str = "search_id",
    item_col: str = "item_id",
    k: int = 10,
) -> float:

    y_true = df[target_col].to_numpy() if target is None else np.asarray(target)
    return ndcg_at_k(
        y_true=y_true,
        y_score=scores,
        groups=df[group_col].to_numpy(),
        item_ids=df[item_col].to_numpy(),
        k=k,
    )


class RankingEvaluator:

    def __init__(self, k: int = 10):
        self.k = k

    def evaluate(self, frame: pd.DataFrame, target, scores) -> dict:
        metrics = {
            f"ndcg@{self.k}": ndcg_from_frame(
                frame,
                scores,
                target=target,
                k=self.k,
            )
        }
        y_binary = (np.asarray(target) > 0).astype(int)
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_binary, scores))
        except ValueError:
            metrics["roc_auc"] = None
        return metrics


class RankingPipeline:

    DEFAULT_MODEL_PARAMS: dict = {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": 42,
        "verbose": False,
        "early_stopping_rounds": 50,
        "auto_class_weights": "Balanced",
        "allow_writing_files": False,
    }

    def __init__(
        self,
        model_path: str | None = None,
        params: dict | None = None,
        model=None,
        text_builder: TextFeatureBuilder | None = None,
        use_text_features: bool = True,
        text_artifacts_path: str | None = None,
        full_data: bool = False,
        train_days=(0, 1, 2),
        val_days=(3,),
        test_days=(4,),
        k: int = 10,
        min_pos_groups: int = 50,
        raise_on_error: bool = False,
    ):
        self.model_path = model_path
        self.params = dict(self.DEFAULT_MODEL_PARAMS)
        if params:
            self.params.update(params)
        self.k = k
        self.raise_on_error = raise_on_error
        self.text_artifacts_path = text_artifacts_path

        self.text_builder = text_builder if use_text_features else None
        if self.text_builder is None and use_text_features:
            self.text_builder = TextFeatureBuilder()
        if self.text_builder is not None and text_artifacts_path:
            self.text_builder.load(text_artifacts_path)

        self.feature_transformer = EDAFeatureTransformer()
        self.selector = FeatureSelector(
            drop_columns=["query", "title", "is_positive_group", "day "],
            allow_non_numeric=True,
        )
        self.splitter = TemporalSplitter3Way(
            train_days=train_days,
            val_days=val_days,
            test_days=test_days,
            min_pos_groups=min_pos_groups,
            full_data=full_data,
        )
        self.evaluator = RankingEvaluator(k=k)

        self.model = model
        self.is_fitted_ = model is not None
        self.fit_result_: dict | None = None

        if model_path:
            self.load_model(model_path)

    def fit(self, df: pd.DataFrame) -> dict:

        result = {
            "trained": False,
            "error": None,
            "full_data": self.splitter.full_data,
            "val": {},
            "test": {},
            "n_features": 0,
            "n_train_rows": 0,
            "n_val_rows": 0,
            "n_test_rows": 0,
            "n_train_pos_groups": 0,
            "n_val_pos_groups": 0,
            "n_test_pos_groups": 0,
        }
        prepared = split = None
        X_train = X_val = X_test = None
        val_frame = test_frame = None
        val_scores = test_scores = None

        try:
            prepared = self._text_stage(df, fit=True)
            prepared = self.feature_transformer.fit_transform(prepared)
            split = self.splitter.split(prepared)
            prepared = None

            self.selector.fit(split.X_train)
            X_train = self.selector.transform(split.X_train)

            if split.has_holdout:
                val_frame = self._eval_frame(split.X_val)
                test_frame = self._eval_frame(split.X_test)
                X_val = self.selector.transform(split.X_val)
                X_test = self.selector.transform(split.X_test)

            if self.model is None:
                self.model = self._build_model()

            self._fit_model(
                self.model,
                X_train,
                split.y_train,
                X_val,
                split.y_val,
            )
            self.is_fitted_ = True

            if split.has_holdout:
                val_scores = self._predict_proba(self.model, X_val)
                test_scores = self._predict_proba(self.model, X_test)
                result["val"] = self.evaluator.evaluate(
                    val_frame,
                    split.target_val,
                    val_scores,
                )
                result["test"] = self.evaluator.evaluate(
                    test_frame,
                    split.target_test,
                    test_scores,
                )

            result.update(split.summary())
            result["n_features"] = len(self.selector.feature_names_out_)
            result["trained"] = True

        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            if self.raise_on_error:
                raise
        finally:
            prepared = split = None
            X_train = X_val = X_test = None
            val_frame = test_frame = None
            val_scores = test_scores = None
            gc.collect()

        self.fit_result_ = result
        return result


    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:

        if self.model is None or not self.is_fitted_:
            raise RuntimeError("Модель не обучена и не загружена")

        prepared = self._text_stage(df, fit=False)
        X = self.feature_transformer.transform(prepared)
        X = self.selector.transform(X)
        return self._predict_proba(self.model, X)


    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(df)


    def load_model(self, path: str | None = None) -> None:

        path = path or self.model_path
        if not path:
            raise ValueError("Не указан путь к модели")
        self.model = self._load_model(path)
        self.model_path = path
        self.is_fitted_ = True

        if self.text_builder is not None and not self.text_builder.is_fitted_:
            text_path = self.text_artifacts_path or self._text_artifacts_path(path)
            if Path(text_path).exists():
                self.text_builder.load(text_path)
                self.text_artifacts_path = text_path


    def save_model(self, path: str | None = None) -> None:

        path = path or self.model_path
        if self.model is None:
            raise RuntimeError("Нет обученной модели для сохранения")
        if not path:
            raise ValueError("Не указан путь для сохранения модели")
        self._save_model(self.model, path)
        self.model_path = path

        if self.text_builder is not None:
            text_path = self.text_artifacts_path or self._text_artifacts_path(path)
            self.text_builder.save(text_path)
            self.text_artifacts_path = text_path

    def close_text_models(self) -> None:
        if self.text_builder is not None:
            self.text_builder.close()

    @staticmethod
    def _text_artifacts_path(model_path: str) -> str:
        path = Path(model_path)
        return str(path.with_name(path.name + ".text.joblib"))

    def _text_stage(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        if self.text_builder is None:
            return df
        if fit:
            return self.text_builder.fit_transform(df)
        return self.text_builder.transform(df)

    def _build_model(self):
        return CatBoostClassifier(**self.params)


    def _fit_model(self, model, X_train, y_train, X_val=None, y_val=None):
        fit_kwargs = {"verbose": False}
        if X_val is not None and y_val is not None:
            fit_kwargs.update(
                eval_set=(X_val, y_val),
                use_best_model=True,
            )

        if isinstance(model, CatBoostClassifier):
            cat_features = [
                column
                for column in X_train.columns
                if not pd.api.types.is_numeric_dtype(X_train[column])
            ]
            if cat_features:
                fit_kwargs["cat_features"] = cat_features

        model.fit(X_train, y_train, **fit_kwargs)


    def _load_model(self, path: str):

        path_obj = Path(path)
        model = CatBoostClassifier()

        if path_obj.suffix.lower() == ".json":
            model.load_model(str(path_obj), format="json")
        else:
            model.load_model(str(path_obj))
        return model


    def _save_model(self, model, path: str) -> None:
        
        path_obj = Path(path)
        if path_obj.suffix.lower() == ".json":
            model.save_model(str(path_obj), format="json")
        else:
            model.save_model(str(path_obj))


    @staticmethod
    def _predict_proba(model, X: pd.DataFrame) -> np.ndarray:
        if hasattr(model, "predict_proba"):
            probabilities = np.asarray(model.predict_proba(X))
            if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
                return probabilities[:, 1]
            return probabilities.ravel()
        return np.asarray(model.predict(X)).ravel()


    @staticmethod
    def _eval_frame(frame: pd.DataFrame) -> pd.DataFrame:
        columns = [c for c in ("search_id", "item_id") if c in frame.columns]
        return frame[columns].copy()
