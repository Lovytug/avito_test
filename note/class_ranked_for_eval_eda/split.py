import pandas as pd

def time_split(
    df: pd.DataFrame,
    val_days: int = 1,
    day_col: str = "day",
    min_val_positive_groups: int = 100,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    days = sorted(df[day_col].unique())
    if len(days) < 2:
        raise ValueError(f"Нужно минимум 2 дня для сплита, есть {len(days)}: {days}")

    if val_days >= len(days):
        raise ValueError(
            f"val_days={val_days} >= числа дней ({len(days)}). "
            f"Уменьши val_days, иначе train пустой."
        )

    cutoff = max(days) - val_days + 1

    train = df[df[day_col] < cutoff].copy()
    val = df[df[day_col] >= cutoff].copy()

    if train.empty:
        raise ValueError(f"Train пустой: cutoff={cutoff}, дни={days}")
    if val.empty:
        raise ValueError(f"Val пустой: cutoff={cutoff}, дни={days}")

    train_pos = (train.groupby("search_id")["target"].max() > 0).sum()
    val_pos = (val.groupby("search_id")["target"].max() > 0).sum()

    if val_pos == 0:
        raise ValueError(
            f"В val (дни {cutoff}..{max(days)}) нет позитивных выдач. "
            f"Уменьши val_days или проверь данные."
        )
    if val_pos < min_val_positive_groups:
        raise ValueError(
            f"В val только {val_pos} позитивных выдач (< {min_val_positive_groups}). "
            f"Метрика будет шумной. Увеличь val_days или уменьши порог."
        )

    overlap = set(train["search_id"]).intersection(set(val["search_id"]))
    if overlap:
        raise ValueError(
            f"Найдено {len(overlap)} search_id в обоих сплитах — "
            f"значит day не константен внутри группы. Проверь данные."
        )

    if verbose:
        print(f"Train: дни {sorted(train[day_col].unique())}, "
              f"{train['search_id'].nunique()} выдач, {len(train):,} строк, "
              f"{train_pos} позитивных")
        print(f"Val:   дни {sorted(val[day_col].unique())}, "
              f"{val['search_id'].nunique()} выдач, {len(val):,} строк, "
              f"{val_pos} позитивных")

    return train, val