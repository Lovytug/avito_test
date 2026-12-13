import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRanker, Pool
import pandas as pd
import numpy as np

class RankingPipeline:
    
    def __init__(self, model_name: str, params: dict | None = None):
        self.model_name = model_name
        self.params = params or {}
        self.model = None
        self.feature_names = None
        self.meta = None

    def _fit_lgbm(self, X, y, group_sizes):
        ds = lgb.Dataset(X, label=y, group=group_sizes)
        params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
                  "label_gain": [0, 1, 2, 3], "verbose": -1, **self.params}
        self.model = lgb.train(params, ds, num_boost_round=self.params.get("n_estimators", 500))

    def _fit_xgb(self, X, y, qid):
        self.model = xgb.XGBRanker(
            objective="rank:ndcg",
            tree_method="hist",
            eval_metric="ndcg@10",
            **self.params
        )
        self.model.fit(X, y, qid=qid)

    def _fit_catboost(self, X, y, group_id):
        self.model = CatBoostRanker(
            loss_function="YetiRank",
            eval_metric="NDCG:top=10",
            **self.params
        )
        self.model.fit(Pool(X, label=y, group_id=group_id))

    def fit(self, df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, meta: dict):
        self.feature_names = list(X.columns)
        self.meta = meta
        order = np.argsort(df["search_id"].to_numpy())
        X_sorted = X.iloc[order]
        y_sorted = y.iloc[order].to_numpy()
        sid_sorted = df["search_id"].iloc[order].to_numpy()

        if self.model_name == "lgbm_lambdarank":
            group_sizes = pd.Series(sid_sorted).value_counts(sort=False).to_numpy()
            self._fit_lgbm(X_sorted, y_sorted, group_sizes)
        elif self.model_name == "xgb_lambdamart":
            qid = pd.factorize(sid_sorted)[0].astype(int)
            self._fit_xgb(X_sorted, y_sorted, qid)
        elif self.model_name == "catboost_yeti":
            self._fit_catboost(X_sorted, y_sorted, sid_sorted)
        else:
            raise ValueError(f"Unknown model: {self.model_name}")

    def predict(self, df: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
        if self.model_name == "catboost_yeti":
            return self.model.predict(X)
        return self.model.predict(X)