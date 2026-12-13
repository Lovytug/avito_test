import argparse
import joblib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import pandas as pd


from ranking_pipeline import RankingPipeline
from text_features import TextFeatureBuilder, TextFeatureConfig


def read_any(path: str) -> pd.DataFrame:
    """читает .csv, .csv.gz, .parquet или .parquet.gz по расширению"""
    p = Path(path)
    name = p.name.lower()
    if name.endswith(".parquet") or name.endswith(".parquet.gz"):
        return pd.read_parquet(p)
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return pd.read_csv(p)
    raise ValueError(f"Неизвестный формат: {p.suffix}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", required=True, help="Путь к train (csv/csv.gz/parquet)")
    parser.add_argument("--model_dir", default="model", help="Куда сохранить модель (joblib)")
    parser.add_argument("--full_data", action="store_true", help="Обучать на всём train (0-4)")
    parser.add_argument("--use_text", action="store_true", help="Считать текстовые признаки")
    parser.add_argument("--use_embedding", action="store_true", help="Использовать эмбеддинги")
    parser.add_argument("--use_cross_encoder", action="store_true", help="Использовать cross-encoder")
    args = parser.parse_args()

    train_df = read_any(args.train_path)
    print(f"Train: {train_df.shape}, дни: {sorted(train_df['day'].unique())}")

    text_builder = None
    if args.use_text:
        text_builder = TextFeatureBuilder(
            config=TextFeatureConfig(show_progress_bar=True),
            use_tfidf=True,
            use_embedding=args.use_embedding,
            use_cross_encoder=args.use_cross_encoder,
        )

    
    pipeline = RankingPipeline(
        text_builder=text_builder,
        use_text_features=args.use_text,
        full_data=args.full_data,
    )

    result = pipeline.fit(train_df)
    print(f"Обучение завершено. Error: {result['error']}")
    print(f"Признаков: {result['n_features']}")
    print(f"Строк в train: {result['n_train_rows']:,}")

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "catboost_pipeline.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()