
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

try:
    from .feature_transformers import CANONICAL_COLUMNS
except ImportError:
    from feature_transformers import CANONICAL_COLUMNS

DEFAULT_DROP_COLUMNS = (
    "search_id",
    "item_id",
    "day",
    "query",
    "title",
    "user_item_hours_since_view",
    "is_positive_group",
    "category",
    "location_id",
    "price",
    "item_age_days",
    "user_item_views_7d",
    "user_item_views_rank",
    "pctr_rank",
    "age_rank",
    "price_vs_user_logcat_median_7d_abs_rank",
    "target",
    "label",
    "user_views_7d",
    "user_logcat_views_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "user_item_views_7d_bin",
    "query_len",
    "title_len",
    "user_item_hours_since_view_is_null",
    "user_logcat_view_share_7d_is_null",
    "user_logcat_hours_since_view_is_null",
    "user_logcat_median_view_price_7d_is_null",
    "price_vs_user_logcat_median_7d_is_null",
)


class FeatureSelector(BaseEstimator, TransformerMixin):

    def __init__(self, drop_columns=None, allow_non_numeric: bool = False):
        self.drop_columns = drop_columns
        self.allow_non_numeric = allow_non_numeric

    def _drop_set(self) -> set:
        if self.drop_columns is None:
            return set(DEFAULT_DROP_COLUMNS)
        return set(self.drop_columns)

    @staticmethod
    def _check_numeric(frame: pd.DataFrame) -> None:
        non_numeric = [
            column
            for column in frame.columns
            if not pd.api.types.is_numeric_dtype(frame[column])
        ]
        if non_numeric:
            raise TypeError(f"Остались нечисловые признаки: {non_numeric}")

    def _output_columns(self, frame: pd.DataFrame) -> list[str]:
        drop = self._drop_set()
        ordered = [c for c in CANONICAL_COLUMNS if c in frame.columns and c not in drop]
        extra = [
            c for c in frame.columns
            if c not in drop and c not in ordered
        ]
        return ordered + extra

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Ожидается pandas.DataFrame")
        columns = self._output_columns(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.dropped_columns_ = [c for c in X.columns if c in self._drop_set()]
        self.feature_names_out_ = np.asarray(columns, dtype=object)
        if not self.allow_non_numeric:
            self._check_numeric(X[columns])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Ожидается pandas.DataFrame")
        columns = getattr(self, "feature_names_out_", None)
        if columns is None:
            columns = self._output_columns(X)
        missing = [c for c in columns if c not in X.columns]
        if missing:
            raise ValueError(f"В датафрейме нет признаков: {missing}")
        result = X[list(columns)].copy()
        if not self.allow_non_numeric:
            self._check_numeric(result)
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)
