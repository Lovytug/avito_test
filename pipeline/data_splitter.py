
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class SplitResult:
    X_train: pd.DataFrame
    y_train: pd.Series
    target_train: pd.Series
    X_val: pd.DataFrame | None = None
    y_val: pd.Series | None = None
    target_val: pd.Series | None = None
    X_test: pd.DataFrame | None = None
    y_test: pd.Series | None = None
    target_test: pd.Series | None = None
    n_train_pos_groups: int = 0
    n_val_pos_groups: int = 0
    n_test_pos_groups: int = 0

    @property
    def has_holdout(self) -> bool:
        return self.X_val is not None and self.X_test is not None

    def summary(self) -> dict:
        return {
            "has_holdout": self.has_holdout,
            "n_train_rows": len(self.X_train),
            "n_val_rows": 0 if self.X_val is None else len(self.X_val),
            "n_test_rows": 0 if self.X_test is None else len(self.X_test),
            "n_train_pos_groups": self.n_train_pos_groups,
            "n_val_pos_groups": self.n_val_pos_groups,
            "n_test_pos_groups": self.n_test_pos_groups,
        }


class TemporalSplitter3Way:

    def __init__(
        self,
        train_days=(0, 1, 2),
        val_days=(3,),
        test_days=(4,),
        day_col: str = "day",
        target_col: str = "target",
        group_col: str = "search_id",
        min_pos_groups: int = 50,
        full_data: bool = False,
        drop_label_cols: bool = True,
    ):
        self.train_days = tuple(train_days)
        self.val_days = tuple(val_days)
        self.test_days = tuple(test_days)
        self.day_col = day_col
        self.target_col = target_col
        self.group_col = group_col
        self.min_pos_groups = min_pos_groups
        self.full_data = full_data
        self.drop_label_cols = drop_label_cols

    def split(self, df: pd.DataFrame) -> SplitResult:
        self._validate_columns(df)
        if self.full_data:
            return self._split_full(df)
        return self._split_holdout(df)

    def _validate_columns(self, df: pd.DataFrame) -> None:
        required = {self.target_col, self.group_col}
        if not self.full_data:
            required.add(self.day_col)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"В датафрейме нет колонок: {sorted(missing)}")

    def _extract(self, part: pd.DataFrame):
        label_columns = [self.target_col, "label"] if self.drop_label_cols else []
        columns = [c for c in label_columns if c in part.columns]
        X = part.drop(columns=columns)
        y = (part[self.target_col] > 0).astype("int8")
        target = part[self.target_col].astype("int64")
        return X, y, target

    def _positive_groups(self, part: pd.DataFrame) -> int:
        return int((part.groupby(self.group_col)[self.target_col].max() > 0).sum())

    def _split_full(self, df: pd.DataFrame) -> SplitResult:
        n_pos = self._positive_groups(df)
        if n_pos == 0:
            raise ValueError("В данных нет позитивных выдач")

        X, y, target = self._extract(df)
        return SplitResult(
            X_train=X,
            y_train=y,
            target_train=target,
            n_train_pos_groups=n_pos,
        )

    def _split_holdout(self, df: pd.DataFrame) -> SplitResult:
        train_days = set(self.train_days)
        val_days = set(self.val_days)
        test_days = set(self.test_days)

        if train_days & val_days or train_days & test_days or val_days & test_days:
            raise ValueError("Дни train/val/test не должны пересекаться")

        available = set(df[self.day_col].dropna().unique().tolist())
        missing = (train_days | val_days | test_days) - available
        if missing:
            raise ValueError(
                f"В данных нет дней: {sorted(missing)}. "
                f"Доступны: {sorted(available)}"
            )

        parts = {
            "train": df[df[self.day_col].isin(train_days)].copy(),
            "val": df[df[self.day_col].isin(val_days)].copy(),
            "test": df[df[self.day_col].isin(test_days)].copy(),
        }

        for name, part in parts.items():
            if part.empty:
                raise ValueError(f"Часть '{name}' пустая")

        positive = {name: self._positive_groups(part) for name, part in parts.items()}
        for name in ("val", "test"):
            if positive[name] < self.min_pos_groups:
                raise ValueError(
                    f"В {name} только {positive[name]} позитивных выдач "
                    f"(< {self.min_pos_groups})"
                )

        X_train, y_train, target_train = self._extract(parts["train"])
        X_val, y_val, target_val = self._extract(parts["val"])
        X_test, y_test, target_test = self._extract(parts["test"])

        return SplitResult(
            X_train=X_train,
            y_train=y_train,
            target_train=target_train,
            X_val=X_val,
            y_val=y_val,
            target_val=target_val,
            X_test=X_test,
            y_test=y_test,
            target_test=target_test,
            n_train_pos_groups=positive["train"],
            n_val_pos_groups=positive["val"],
            n_test_pos_groups=positive["test"],
        )
