"""
Feature engineering for the LeadScore AI system.

Design rules (to keep evaluation honest and serving consistent):

* every feature is a deterministic function of the same lead's raw columns;
* nothing is fitted on the data (no maxima, quantiles or target statistics), so the
  training and serving paths are identical and cross-validation cannot leak;
* no category is hand-picked after looking at conversion rates.

Scaling, outlier capping and one-hot encoding live in the sklearn pipeline
(see ``ModelTrainer``), where they are fitted on training folds only.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ..core import constants

logger = logging.getLogger(__name__)

ENGINEERED_NUMERIC = [
    "email_open_rate",
    "email_response_rate",
    "total_touchpoints",
    "touchpoints_per_30_days",
    "log_revenue",
    "log_skus",
]


class SimpleOutlierCapper(BaseEstimator, TransformerMixin):
    """Cap outliers with the IQR rule. Bounds are learned on the training data only."""

    def __init__(self, multiplier: float = 1.5):
        self.multiplier = multiplier
        self.bounds_ = {}

    def fit(self, X: pd.DataFrame, y=None):
        self.bounds_ = {}
        for col in X.columns:
            q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
            iqr = q3 - q1
            self.bounds_[col] = {"lower": q1 - self.multiplier * iqr, "upper": q3 + self.multiplier * iqr}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in X.columns:
            if col in self.bounds_:
                out[col] = out[col].clip(lower=self.bounds_[col]["lower"], upper=self.bounds_[col]["upper"])
        return out


class FeatureEngineer:
    """Adds simple, transparent ratios and counts to the raw lead columns."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        # Kept for artifact compatibility: nothing is fitted, so this stays empty.
        self.reference_stats: Dict[str, float] = {}

    @staticmethod
    def create_features(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        sent = out["emails_enviados"].astype(float)
        opened = out["emails_abertos"].astype(float)
        out["email_open_rate"] = np.where(sent > 0, opened / sent.where(sent > 0, 1), 0.0)
        out["email_response_rate"] = np.where(opened > 0, out["emails_respondidos"] / opened.where(opened > 0, 1), 0.0)
        out["total_touchpoints"] = (
            out["emails_enviados"] + out["reunioes_realizadas"] + out["download_whitepaper"] + out["demo_solicitada"]
        )
        out["touchpoints_per_30_days"] = out["total_touchpoints"] / (out["days_since_first_touch"] + 1) * 30
        out["log_revenue"] = np.log1p(out["faturamento_anual_milhoes"])
        out["log_skus"] = np.log1p(out["numero_SKUs"])
        return out

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
        return self.create_features(df), self.reference_stats

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.create_features(df)

    def get_final_feature_set(self) -> Dict[str, list]:
        return {
            "numeric_features": constants.NUMERIC_FEATURES + ENGINEERED_NUMERIC,
            "categorical_features": list(constants.CATEGORICAL_FEATURES),
            "binary_features": list(constants.BINARY_FEATURES),
        }
