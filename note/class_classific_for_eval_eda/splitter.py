import pandas as pd

class TemporalSplitter:

    def __init__(self, val_days: int = 1, day_col: str = "day", min_val_pos_groups: int = 50):
        self.val_days = val_days
        self.day_col = day_col
        self.min_val_pos_groups = min_val_pos_groups

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        days = sorted(df[self.day_col].unique())
        if len(days) < 2:
            raise ValueError(f"Нужно минимум 2 дня для сплита, есть {len(days)}")
        
        if self.val_days >= len(days):
            raise ValueError(f"val_days={self.val_days} >= числа дней ({len(days)})")
        
        cutoff = max(days) - self.val_days + 1
        
        train = df[df[self.day_col] < cutoff].copy()
        val = df[df[self.day_col] >= cutoff].copy()
        
        val_pos_groups = (val.groupby("search_id")["target"].max() > 0).sum()
        if val_pos_groups < self.min_val_pos_groups:
            raise ValueError(f"В val только {val_pos_groups} позитивных выдач. Слишком мало для надежной метрики.")
            
        print(f"Train: дни {sorted(train[self.day_col].unique())}, {len(train):,} строк")
        print(f"Val:   дни {sorted(val[self.day_col].unique())}, {len(val):,} строк ({val_pos_groups} позитивных выдач)")
        
        return train, val