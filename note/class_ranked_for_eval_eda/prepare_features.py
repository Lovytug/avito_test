import numpy as np
import pandas as pd

ID_COLS = {"search_id", "item_id"}
TARGET_COL = "target"

def prepare_features(
    df: pd.DataFrame,
    cat_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
    scale_numeric: bool = True,
) -> tuple[pd.DataFrame, list[str], dict]:

    df = df.copy()
    cat_cols = cat_cols or ["category", "location_id"]
    text_cols = text_cols or ["query", "title"]

    num_cols = [
        c for c in df.columns
        if c not in ID_COLS and c != TARGET_COL and c not in cat_cols + text_cols
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    for c in ["price", "item_age_days"]:
        if c in df.columns:
            df[f"log_{c}"] = np.log1p(df[c].clip(lower=0))
            num_cols.append(f"log_{c}")

    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype("category").cat.codes.astype("int32")

    if "query" in df.columns and "title" in df.columns:
        q = df["query"].fillna("").astype(str).str.lower()
        t = df["title"].fillna("").astype(str).str.lower()
        df["title_len"] = t.str.len()
        df["query_len"] = q.str.len()
        q_tokens = q.str.split().apply(set)
        t_tokens = t.str.split().apply(set)
        df["token_overlap"] = [len(qt & tt) / max(1, len(qt)) for qt, tt in zip(q_tokens, t_tokens)]
        num_cols += ["title_len", "query_len", "token_overlap"]

    if scale_numeric and num_cols:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols].astype(float))

    feature_names = num_cols + [c for c in cat_cols if c in df.columns]
    X = df[feature_names].copy()
    meta = {"categorical_features": [c for c in cat_cols if c in df.columns], "numeric_features": num_cols}
    return X, feature_names, meta