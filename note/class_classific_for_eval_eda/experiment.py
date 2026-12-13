import mlflow
import pandas as pd
import numpy as np
from typing import List, Dict, Any

from .splitter import TemporalSplitter
from .model import get_model
from .evaluator import Evaluator

class RankingExperiment:

    def __init__(
        self,
        experiment_name: str = "ranking_binary_cls",
        tracking_uri: str = "sqlite:///mlflow.db",
        splitter: TemporalSplitter = None,
        evaluator: Evaluator = None,
        drop_cols: List[str] = None
    ):
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.splitter = splitter or TemporalSplitter()
        self.evaluator = evaluator or Evaluator()
        
        self.base_drop_cols = {"search_id", "item_id", "target", "label", "is_positive_group"}
        if drop_cols:
            self.base_drop_cols.update(drop_cols)
            
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

    def _prepare_features(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]:

        y_train = (train_df["target"] > 0).astype(int)
        y_val = (val_df["target"] > 0).astype(int)

        candidate_cols = [
            c for c in train_df.columns 
            if c not in self.base_drop_cols 
            and c in val_df.columns
        ]
        
        feature_cols = []
        dropped_cols = []
        for c in candidate_cols:
            if pd.api.types.is_numeric_dtype(train_df[c]):
                feature_cols.append(c)
            else:
                dropped_cols.append(c)

        if dropped_cols:
            print(f"Отброшены нечисловые колонки: {dropped_cols}")

        X_train = train_df[feature_cols].copy()
        X_val = val_df[feature_cols].copy()

        X_train = X_train.fillna(-999)
        X_val = X_val.fillna(-999)

        return X_train, y_train, X_val, y_val, feature_cols

    def run(self, df: pd.DataFrame, model_names: List[str]) -> Dict[str, Dict[str, float]]:

        print("Запуск эксперимента")
        
        train_df, val_df = self.splitter.split(df)
        
        X_train, y_train, X_val, y_val, feature_cols = self._prepare_features(train_df, val_df)
        print(f"Используется {len(feature_cols)} признаков для обучения.")

        results = {}

        for model_name in model_names:
            print(f"\nОбучение модели: {model_name}")
            
            with mlflow.start_run(run_name=model_name):
                mlflow.log_param("model", model_name)
                mlflow.log_param("n_features", len(feature_cols))
                mlflow.log_param("features", ",".join(feature_cols))
                
                model = get_model(model_name)
                model.fit(X_train, y_train, X_val, y_val)
                
                val_scores = model.predict_proba(X_val)
                
                metrics = self.evaluator.evaluate(val_df, val_scores)
                
                self.evaluator.log_to_mlflow(metrics)
                self.evaluator.print_metrics(model_name, metrics)
                
                results[model_name] = metrics

        print("\nВсе эксперименты завершены")
        return results