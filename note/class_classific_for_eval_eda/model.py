import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from typing import Any

class BaseModelWrapper:

    def __init__(self, name: str, params: dict = None):
        self.name = name
        self.params = params or {}
        self.model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame = None, y_val: pd.Series = None):
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:

        raise NotImplementedError


class LGBMClassifierWrapper(BaseModelWrapper):
    def __init__(self, params: dict = None):
        super().__init__("LGBM", params)
        default_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "min_data_in_leaf": 200,
            "class_weight": "balanced",
            "n_estimators": 500,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1
        }
        default_params.update(self.params)
        self.params = default_params

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.model = lgb.LGBMClassifier(**self.params)
        
        callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)] if X_val is not None else []
        eval_set = [(X_val, y_val)] if X_val is not None else None
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            callbacks=callbacks
        )
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]



class XGBClassifierWrapper(BaseModelWrapper):
    def __init__(self, params: dict = None):
        super().__init__("XGB", params)
        default_params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "max_depth": 6,
            "learning_rate": 0.05,
            "min_child_weight": 200,
            "scale_pos_weight": 50,
            "n_estimators": 500,
            "random_state": 42,
            "n_jobs": -1,
            "early_stopping_rounds": 50
        }
        default_params.update(self.params)
        self.params = default_params

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.model = xgb.XGBClassifier(**self.params)
        
        eval_set = [(X_val, y_val)] if X_val is not None else None
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]



class CatBoostClassifierWrapper(BaseModelWrapper):
    def __init__(self, params: dict = None):
        super().__init__("CatBoost", params)
        default_params = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "depth": 6,
            "learning_rate": 0.05,
            "iterations": 500,
            "auto_class_weights": "Balanced",
            "random_seed": 42,
            "verbose": False,
            "early_stopping_rounds": 50
        }
        default_params.update(self.params)
        self.params = default_params

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.model = CatBoostClassifier(**self.params)
        
        eval_set = (X_val, y_val) if X_val is not None else None
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            use_best_model=True
        )
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

def get_model(name: str, params: dict = None) -> BaseModelWrapper:
    name = name.lower()
    if "lgbm" in name:
        return LGBMClassifierWrapper(params)
    elif "xgb" in name:
        return XGBClassifierWrapper(params)
    elif "catboost" in name:
        return CatBoostClassifierWrapper(params)
    else:
        raise ValueError(f"Неизвестная модель: {name}")