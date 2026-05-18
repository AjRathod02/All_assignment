"""Shared preprocessing utilities for the Titanic logistic regression assignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def iqr_bounds(series: pd.Series, factor: float = 1.5) -> tuple[float, float, pd.Series]:
    """Return (lower_fence, upper_fence, outlier_mask) using the IQR rule."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    mask = (series < lower) | (series > upper)
    return float(lower), float(upper), mask


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Winsorize selected numeric columns to IQR fences learned on training data."""

    def __init__(self, columns: list[str] | None = None, factor: float = 1.5):
        self.columns = columns or []
        self.factor = factor

    def fit(self, X, y=None):
        X_df = self._to_frame(X)
        self.bounds_: dict[str, tuple[float, float]] = {}
        for col in self.columns:
            lo, hi, _ = iqr_bounds(X_df[col], self.factor)
            self.bounds_[col] = (lo, hi)
        return self

    def transform(self, X):
        X_df = self._to_frame(X).copy()
        for col in self.columns:
            lo, hi = self.bounds_[col]
            X_df[col] = X_df[col].clip(lower=lo, upper=hi)
        return X_df

    @staticmethod
    def _to_frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)
