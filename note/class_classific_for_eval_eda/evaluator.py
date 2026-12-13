import numpy as np
import pandas as pd
import mlflow
from sklearn.metrics import roc_auc_score, f1_score

class Evaluator:

    def __init__(self, k: int = 10, f1_threshold: float = 0.5):
        self.k = k
        self.f1_threshold = f1_threshold


    def ndcg_at_k(self, df: pd.DataFrame, scores: np.ndarray, target_col: str = "target", group_col: str = "search_id") -> float:

        data = df[[group_col, "item_id", target_col]].copy()
        data["score"] = scores

        ndcgs = []
        for _, group in data.groupby(group_col):
            y = group[target_col].to_numpy()
            if y.max() == 0:
                continue

            ranked = group.sort_values(by=["score", "item_id"], ascending=[False, True])
            
            ideal = np.sort(y)[::-1]

            discounts = np.log2(np.arange(2, self.k + 2))
            
            dcg = (ranked[target_col].to_numpy()[:self.k] / discounts[:min(self.k, len(group))]).sum()
            idcg = (ideal[:self.k] / discounts[:min(self.k, len(group))]).sum()

            if idcg > 0:
                ndcgs.append(dcg / idcg)

        return float(np.mean(ndcgs)) if ndcgs else 0.0

    def evaluate(self, df: pd.DataFrame, scores: np.ndarray, prefix: str = "") -> dict:

        ndcg = self.ndcg_at_k(df, scores)
        
        y_true_bin = (df["target"] > 0).astype(int)
        try:
            roc_auc = roc_auc_score(y_true_bin, scores)
        except ValueError:
            roc_auc = 0.0

        y_pred_bin = (scores >= self.f1_threshold).astype(int)
        f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)

        metrics = {
            f"{prefix}ndcg_{self.k}": ndcg,
            f"{prefix}roc_auc": roc_auc,
            f"{prefix}f1": f1
        }

        return metrics


    def log_to_mlflow(self, metrics: dict):

        for name, value in metrics.items():
            mlflow.log_metric(name, value)


    def print_metrics(self, model_name: str, metrics: dict):

        print(model_name)
        print(f"NDCG@10: {metrics.get('ndcg_10', 0):.6f}")
        print(f"ROC AUC: {metrics.get('roc_auc', 0):.6f}")
        print(f"F1: {metrics.get('f1', 0):.6f}")