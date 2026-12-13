

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

GROUP_COL = "search_id"

SOURCE_COLUMNS = [
    "search_id",
    "item_id",
    "day",
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "query",
    "title",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "target",
    "is_positive_group",
    "label",
    "price_log",
    "item_age_days_log",
    "user_item_views_7d_log",
    "age_rank",
    "age_pct",
    "pctr_rank",
    "pctr_pct",
    "has_item_views",
    "user_item_views_rank",
    "user_item_views_pct",
    "price_vs_user_logcat_median_7d_abs",
    "price_vs_user_logcat_median_7d_abs_pct",
    "price_vs_user_logcat_median_7d_abs_rank",
    "emb_cos",
    "tfidf_text_cos",
    "cross_encoder_score",
    "emb_cos_pct",
    "tfidf_text_cos_pct",
    "cross_encoder_score_pct",
]

ADDED_COLUMNS = [
    "user_views_7d_log",
    "user_item_views_7d_bin",
    "user_logcat_views_7d_log",
    "user_item_hours_since_view_is_null",
    "user_logcat_view_share_7d_is_null",
    "user_logcat_hours_since_view_log",
    "user_logcat_hours_since_view_is_null",
    "user_logcat_median_view_price_7d_log",
    "user_logcat_median_view_price_7d_is_null",
    "price_vs_user_logcat_median_7d_is_null",
    "query_len",
    "title_len",
]

CANONICAL_COLUMNS = SOURCE_COLUMNS + [c for c in ADDED_COLUMNS if c not in SOURCE_COLUMNS]


def _add_log1p(df: pd.DataFrame, src: str, dst: str) -> None:
    if src in df.columns:
        values = pd.to_numeric(df[src], errors="coerce").clip(lower=0)
        df[dst] = np.log1p(values)


def _add_group_rank(
    df: pd.DataFrame,
    src: str,
    dst: str,
    *,
    pct: bool,
    ascending: bool,
    method: str = "average",
) -> None:
    if GROUP_COL in df.columns and src in df.columns:
        df[dst] = df.groupby(GROUP_COL)[src].rank(
            pct=pct,
            ascending=ascending,
            method=method,
        )


def _add_null_indicator(df: pd.DataFrame, src: str) -> None:
    if src in df.columns:
        df[f"{src}_is_null"] = df[src].isna().astype("int8")


class BaseFeatureTransformer(BaseEstimator, TransformerMixin):

    column: str = ""

    def fit(self, X: pd.DataFrame, y=None):
        if isinstance(X, pd.DataFrame):
            self.n_features_in_ = X.shape[1]
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Ожидается pandas.DataFrame")
        result = X.copy()
        self._apply(result)
        return result

    def _apply(self, df: pd.DataFrame) -> None:
        raise NotImplementedError


class SearchIdFeature(BaseFeatureTransformer):
    column = "search_id"

    def _apply(self, df: pd.DataFrame) -> None:
        pass


class ItemIdFeature(BaseFeatureTransformer):
    column = "item_id"

    def _apply(self, df: pd.DataFrame) -> None:
        pass


class DayFeature(BaseFeatureTransformer):
    column = "day"

    def _apply(self, df: pd.DataFrame) -> None:
        pass


class PctrFeature(BaseFeatureTransformer):
    column = "pctr"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(df, "pctr", "pctr_rank", pct=False, ascending=False, method="min")
        _add_group_rank(df, "pctr", "pctr_pct", pct=True, ascending=True, method="average")


class PriceFeature(BaseFeatureTransformer):
    column = "price"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(df, "price", "price_log")


class ItemAgeDaysFeature(BaseFeatureTransformer):
    column = "item_age_days"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(df, "item_age_days", "item_age_days_log")
        _add_group_rank(df, "item_age_days", "age_rank", pct=False, ascending=True, method="average")
        _add_group_rank(df, "item_age_days", "age_pct", pct=True, ascending=True, method="average")


class CategoryFeature(BaseFeatureTransformer):
    column = "category"

    def _apply(self, df: pd.DataFrame) -> None:
        pass


class LocationIdFeature(BaseFeatureTransformer):
    column = "location_id"

    def _apply(self, df: pd.DataFrame) -> None:
        pass


class QueryFeature(BaseFeatureTransformer):
    column = "query"

    def _apply(self, df: pd.DataFrame) -> None:
        if "query" in df.columns:
            df["query_len"] = df["query"].fillna("").astype(str).str.len().astype("int32")


class TitleFeature(BaseFeatureTransformer):
    column = "title"

    def _apply(self, df: pd.DataFrame) -> None:
        if "title" in df.columns:
            df["title_len"] = df["title"].fillna("").astype(str).str.len().astype("int32")


class UserKnownFeature(BaseFeatureTransformer):
    column = "user_known"

    def _apply(self, df: pd.DataFrame) -> None:
        pass


class UserHistoryPresentFeature(BaseFeatureTransformer):
    column = "user_history_present"

    def _apply(self, df: pd.DataFrame) -> None:
        pass


class UserViews7dFeature(BaseFeatureTransformer):
    column = "user_views_7d"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(df, "user_views_7d", "user_views_7d_log")


class UserItemViews7dFeature(BaseFeatureTransformer):
    column = "user_item_views_7d"

    def _apply(self, df: pd.DataFrame) -> None:
        if "user_item_views_7d" not in df.columns:
            return
        values = pd.to_numeric(df["user_item_views_7d"], errors="coerce")
        _add_log1p(df, "user_item_views_7d", "user_item_views_7d_log")
        df["has_item_views"] = (values > 0).astype("int8")
        df["user_item_views_7d_bin"] = np.select(
            [values.isna(), values <= 0, values <= 2],
            [np.nan, 0, 1],
            default=2,
        )
        _add_group_rank(
            df,
            "user_item_views_7d",
            "user_item_views_rank",
            pct=False,
            ascending=False,
            method="average",
        )
        _add_group_rank(
            df,
            "user_item_views_7d",
            "user_item_views_pct",
            pct=True,
            ascending=False,
            method="average",
        )


class UserLogcatViews7dFeature(BaseFeatureTransformer):
    column = "user_logcat_views_7d"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(df, "user_logcat_views_7d", "user_logcat_views_7d_log")


class UserItemHoursSinceViewFeature(BaseFeatureTransformer):
    column = "user_item_hours_since_view"

    def _apply(self, df: pd.DataFrame) -> None:
        if "user_item_hours_since_view" not in df.columns:
            return
        df["user_item_hours_since_view"] = pd.to_numeric(
            df["user_item_hours_since_view"],
            errors="coerce",
        )
        _add_null_indicator(df, "user_item_hours_since_view")


class UserLogcatViewShare7dFeature(BaseFeatureTransformer):
    column = "user_logcat_view_share_7d"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_null_indicator(df, "user_logcat_view_share_7d")


class UserLogcatHoursSinceViewFeature(BaseFeatureTransformer):
    column = "user_logcat_hours_since_view"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(df, "user_logcat_hours_since_view", "user_logcat_hours_since_view_log")
        _add_null_indicator(df, "user_logcat_hours_since_view")


class UserLogcatMedianViewPrice7dFeature(BaseFeatureTransformer):
    column = "user_logcat_median_view_price_7d"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(
            df,
            "user_logcat_median_view_price_7d",
            "user_logcat_median_view_price_7d_log",
        )
        _add_null_indicator(df, "user_logcat_median_view_price_7d")


class PriceVsUserLogcatMedian7dFeature(BaseFeatureTransformer):
    column = "price_vs_user_logcat_median_7d"

    def _apply(self, df: pd.DataFrame) -> None:
        if "price_vs_user_logcat_median_7d" not in df.columns:
            return
        values = pd.to_numeric(df["price_vs_user_logcat_median_7d"], errors="coerce")
        df["price_vs_user_logcat_median_7d_abs"] = values.abs()
        _add_group_rank(
            df,
            "price_vs_user_logcat_median_7d_abs",
            "price_vs_user_logcat_median_7d_abs_pct",
            pct=True,
            ascending=True,
            method="average",
        )
        _add_group_rank(
            df,
            "price_vs_user_logcat_median_7d_abs",
            "price_vs_user_logcat_median_7d_abs_rank",
            pct=False,
            ascending=True,
            method="average",
        )
        _add_null_indicator(df, "price_vs_user_logcat_median_7d")


class TargetFeature(BaseFeatureTransformer):
    column = "target"

    def _apply(self, df: pd.DataFrame) -> None:
        pass


class IsPositiveGroupFeature(BaseFeatureTransformer):
    column = "is_positive_group"

    def _apply(self, df: pd.DataFrame) -> None:
        if "is_positive_group" in df.columns:
            df["is_positive_group"] = df["is_positive_group"].fillna(False).astype("int8")


class LabelFeature(BaseFeatureTransformer):
    column = "label"

    def _apply(self, df: pd.DataFrame) -> None:
        if "target" in df.columns:
            df["label"] = (pd.to_numeric(df["target"], errors="coerce") > 0).astype("int32")
        elif "label" in df.columns:
            df["label"] = df["label"].astype("int32")


class PriceLogFeature(BaseFeatureTransformer):
    column = "price_log"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(df, "price", "price_log")


class ItemAgeDaysLogFeature(BaseFeatureTransformer):
    column = "item_age_days_log"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(df, "item_age_days", "item_age_days_log")


class UserItemViews7dLogFeature(BaseFeatureTransformer):
    column = "user_item_views_7d_log"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_log1p(df, "user_item_views_7d", "user_item_views_7d_log")


class AgeRankFeature(BaseFeatureTransformer):
    column = "age_rank"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(df, "item_age_days", "age_rank", pct=False, ascending=True, method="average")


class AgePctFeature(BaseFeatureTransformer):
    column = "age_pct"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(df, "item_age_days", "age_pct", pct=True, ascending=True, method="average")


class PctrRankFeature(BaseFeatureTransformer):
    column = "pctr_rank"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(df, "pctr", "pctr_rank", pct=False, ascending=False, method="min")


class PctrPctFeature(BaseFeatureTransformer):
    column = "pctr_pct"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(df, "pctr", "pctr_pct", pct=True, ascending=True, method="average")


class HasItemViewsFeature(BaseFeatureTransformer):
    column = "has_item_views"

    def _apply(self, df: pd.DataFrame) -> None:
        if "user_item_views_7d" in df.columns:
            df["has_item_views"] = (
                pd.to_numeric(df["user_item_views_7d"], errors="coerce") > 0
            ).astype("int8")


class UserItemViewsRankFeature(BaseFeatureTransformer):
    column = "user_item_views_rank"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(
            df,
            "user_item_views_7d",
            "user_item_views_rank",
            pct=False,
            ascending=False,
            method="average",
        )


class UserItemViewsPctFeature(BaseFeatureTransformer):
    column = "user_item_views_pct"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(
            df,
            "user_item_views_7d",
            "user_item_views_pct",
            pct=True,
            ascending=False,
            method="average",
        )


class PriceVsUserLogcatMedian7dAbsFeature(BaseFeatureTransformer):
    column = "price_vs_user_logcat_median_7d_abs"

    def _apply(self, df: pd.DataFrame) -> None:
        if "price_vs_user_logcat_median_7d" in df.columns:
            df["price_vs_user_logcat_median_7d_abs"] = pd.to_numeric(
                df["price_vs_user_logcat_median_7d"],
                errors="coerce",
            ).abs()


class PriceVsUserLogcatMedian7dAbsPctFeature(BaseFeatureTransformer):
    column = "price_vs_user_logcat_median_7d_abs_pct"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(
            df,
            "price_vs_user_logcat_median_7d_abs",
            "price_vs_user_logcat_median_7d_abs_pct",
            pct=True,
            ascending=True,
            method="average",
        )


class PriceVsUserLogcatMedian7dAbsRankFeature(BaseFeatureTransformer):
    column = "price_vs_user_logcat_median_7d_abs_rank"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(
            df,
            "price_vs_user_logcat_median_7d_abs",
            "price_vs_user_logcat_median_7d_abs_rank",
            pct=False,
            ascending=True,
            method="average",
        )


class EmbCosFeature(BaseFeatureTransformer):
    column = "emb_cos"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(df, "emb_cos", "emb_cos_pct", pct=True, ascending=True, method="average")


class TfidfTextCosFeature(BaseFeatureTransformer):
    column = "tfidf_text_cos"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(
            df,
            "tfidf_text_cos",
            "tfidf_text_cos_pct",
            pct=True,
            ascending=True,
            method="average",
        )


class CrossEncoderScoreFeature(BaseFeatureTransformer):
    column = "cross_encoder_score"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(
            df,
            "cross_encoder_score",
            "cross_encoder_score_pct",
            pct=True,
            ascending=True,
            method="average",
        )


class EmbCosPctFeature(BaseFeatureTransformer):
    column = "emb_cos_pct"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(df, "emb_cos", "emb_cos_pct", pct=True, ascending=True, method="average")


class TfidfTextCosPctFeature(BaseFeatureTransformer):
    column = "tfidf_text_cos_pct"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(
            df,
            "tfidf_text_cos",
            "tfidf_text_cos_pct",
            pct=True,
            ascending=True,
            method="average",
        )


class CrossEncoderScorePctFeature(BaseFeatureTransformer):
    column = "cross_encoder_score_pct"

    def _apply(self, df: pd.DataFrame) -> None:
        _add_group_rank(
            df,
            "cross_encoder_score",
            "cross_encoder_score_pct",
            pct=True,
            ascending=True,
            method="average",
        )


FEATURE_TRANSFORMER_CLASSES = (
    SearchIdFeature,
    ItemIdFeature,
    DayFeature,
    PctrFeature,
    PriceFeature,
    ItemAgeDaysFeature,
    CategoryFeature,
    LocationIdFeature,
    QueryFeature,
    TitleFeature,
    UserKnownFeature,
    UserHistoryPresentFeature,
    UserViews7dFeature,
    UserItemViews7dFeature,
    UserLogcatViews7dFeature,
    UserItemHoursSinceViewFeature,
    UserLogcatViewShare7dFeature,
    UserLogcatHoursSinceViewFeature,
    UserLogcatMedianViewPrice7dFeature,
    PriceVsUserLogcatMedian7dFeature,
    TargetFeature,
    IsPositiveGroupFeature,
    LabelFeature,
    PriceLogFeature,
    ItemAgeDaysLogFeature,
    UserItemViews7dLogFeature,
    AgeRankFeature,
    AgePctFeature,
    PctrRankFeature,
    PctrPctFeature,
    HasItemViewsFeature,
    UserItemViewsRankFeature,
    UserItemViewsPctFeature,
    PriceVsUserLogcatMedian7dAbsFeature,
    PriceVsUserLogcatMedian7dAbsPctFeature,
    PriceVsUserLogcatMedian7dAbsRankFeature,
    EmbCosFeature,
    TfidfTextCosFeature,
    CrossEncoderScoreFeature,
    EmbCosPctFeature,
    TfidfTextCosPctFeature,
    CrossEncoderScorePctFeature,
)


class EDAFeatureTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, transformers=None):
        self.transformers = transformers

    def _make_transformers(self):
        if self.transformers is None:
            return [cls() for cls in FEATURE_TRANSFORMER_CLASSES]
        return list(self.transformers)

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Ожидается pandas.DataFrame")
        self.transformers_ = self._make_transformers()
        for transformer in self.transformers_:
            transformer.fit(X, y)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.feature_names_out_ = None
        return self

    def _transform_impl(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Ожидается pandas.DataFrame")
        result = X.copy()
        transformers = getattr(self, "transformers_", None)
        if transformers is None:
            transformers = self._make_transformers()
        for transformer in transformers:
            transformer._apply(result)
        ordered = [c for c in CANONICAL_COLUMNS if c in result.columns]
        extra = [c for c in result.columns if c not in ordered]
        return result[ordered + extra]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = self._transform_impl(X)
        names = getattr(self, "feature_names_out_", None)
        if names is not None:
            ordered = [c for c in names if c in result.columns]
            extra = [c for c in result.columns if c not in ordered]
            result = result[ordered + extra]
        return result

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        self.fit(X, y)
        result = self._transform_impl(X)
        self.feature_names_out_ = np.asarray(result.columns, dtype=object)
        return result
