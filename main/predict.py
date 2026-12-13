import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import joblib
import numpy as np
import pandas as pd


def read_any(path: str) -> pd.DataFrame:
    p = Path(path)
    name = p.name.lower()
    if name.endswith(".parquet") or name.endswith(".parquet.gz"):
        return pd.read_parquet(p)
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return pd.read_csv(p)
    raise ValueError(f"Неизвестный формат: {p.suffix}")


def main():

    BASE_DIR = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", required=True, help="Путь к test (csv/csv.gz/parquet)")
    parser.add_argument(
        "--model_path",
        default=str(BASE_DIR / "model" / "catboost_pipeline.joblib"),
        help="Путь к joblib-пайплайну",
    )
    parser.add_argument(
        "--output_dir",
        default=str(BASE_DIR / "output"),
        help="Куда сохранять submission",
    )
    args = parser.parse_args()

    print(f"Загружаем модель: {args.model_path}")
    pipeline = joblib.load(args.model_path)
    print(f"is_fitted: {pipeline.is_fitted_}")

    test_df = read_any(args.test_path)
    print(f"Test: {test_df.shape}")

    print("Считаем предсказания...")
    scores = pipeline.predict_proba(test_df)
    print(
        f"Предсказания: min={scores.min():.4f}, "
        f"max={scores.max():.4f}, mean={scores.mean():.4f}"
    )

    submission = pd.DataFrame({
        "search_id": test_df["search_id"],
        "item_id": test_df["item_id"],
        "score": scores,
    })

    assert submission["score"].notna().all(), "Есть NaN в score!"
    assert np.isfinite(submission["score"]).all(), "Есть inf в score!"
    assert not submission.duplicated(["search_id", "item_id"]).any(), (
        "Есть дубликаты (search_id, item_id)!"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    timestamped_path = output_dir / f"submission_{timestamp}.csv"
    latest_path = output_dir / "submission_latest.csv"

    submission.to_csv(timestamped_path, index=False)
    submission.to_csv(latest_path, index=False)

    print(f"Submission сохранён: {timestamped_path} ({len(submission):,} строк)")
    print(f"Копия:               {latest_path}")


if __name__ == "__main__":
    main()