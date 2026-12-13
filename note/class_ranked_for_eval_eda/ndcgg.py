import numpy as np
import pandas as pd

def ndcg_at_10(df: pd.DataFrame, scores: np.ndarray, k: int = 10) -> float:

    data = df[["search_id", "item_id", "target"]].copy()
    data["score"] = scores
    ndcgs = []
    for sid, grp in data.groupby("search_id"):
        y = grp["target"].to_numpy()
        if y.max() == 0:
            continue
        ranked = grp.sort_values(["score", "item_id"], ascending=[False, True])
        ideal = np.sort(y)[::-1]
        discounts = np.log2(np.arange(2, k + 2))
        dcg = (ranked["target"].to_numpy()[:k] / discounts[:min(k, len(grp))]).sum()
        idcg = (ideal[:k] / discounts[:min(k, len(grp))]).sum()
        if idcg > 0:
            ndcgs.append(dcg / idcg)
    return float(np.mean(ndcgs)) if ndcgs else 0.0