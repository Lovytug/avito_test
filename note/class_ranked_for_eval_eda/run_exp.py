import mlflow
import time
import pandas as pd
from .split import time_split
from .prepare_features import prepare_features
from .ndcgg import ndcg_at_10
from .model import RankingPipeline



def run_experiment(
    train_df: pd.DataFrame,
    model_names: list[str],
    cat_cols: list[str] | None = None,
    scale_numeric: bool = True,
    experiment_name: str = "ranking_baseline",
    val_days: int = 3,
):
    mlflow.set_experiment(experiment_name)
    tr, va = time_split(train_df, val_days=val_days)
    X_tr, feat_names, meta = prepare_features(tr, cat_cols=cat_cols, scale_numeric=scale_numeric)
    X_va, _, _ = prepare_features(va, cat_cols=cat_cols, scale_numeric=scale_numeric)
    X_va = X_va.reindex(columns=feat_names, fill_value=0)

    results = {}
    for name in model_names:
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            pipe = RankingPipeline(name)
            pipe.fit(tr, X_tr, tr["target"], meta)
            scores = pipe.predict(va, X_va)
            ndcg = ndcg_at_10(va, scores, k=10)
            elapsed = time.time() - t0

            mlflow.log_params({"model": name, **pipe.params})
            mlflow.log_metric("ndcg_at_10", ndcg)
            mlflow.log_metric("train_time_sec", elapsed)
            mlflow.log_metric("n_train_groups", tr["search_id"].nunique())
            mlflow.log_metric("n_val_groups", va["search_id"].nunique())
            print(f"{name:20s} NDCG@10 = {ndcg:.6f}  ({elapsed:.1f}s)")
            results[name] = ndcg

    print("\nSummary")
    for k, v in sorted(results.items(), key=lambda x: -x[1]):
        print(f"{k:20s} {v:.6f}")
    return results