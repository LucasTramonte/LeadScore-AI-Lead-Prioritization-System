"""Evaluation utilities: leakage-safe cross-validation, business KPIs and interpretability.

Everything here works on out-of-fold (OOF) predictions: each lead is scored by a
model that never saw it, and never saw any other lead of the same company
(``StratifiedGroupKFold`` on ``company_group``).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

# --------------------------------------------------------------------------- metrics


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Weighted mean gap between predicted probability and observed rate (equal-width bins)."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def classification_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


# ------------------------------------------------------------------ cross-validation


def _fit_predict(pipeline, X_tr, y_tr, X_te):
    model = clone(pipeline)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def repeated_oof(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: Optional[pd.Series],
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
    n_jobs: int = -1,
) -> Tuple[np.ndarray, List[float]]:
    """Repeated stratified (group) K-fold.

    Returns the OOF probabilities of every repeat, shape (n_repeats, n_samples), and
    the AUC of every individual fold.
    """
    oof = np.zeros((n_repeats, len(X)))
    jobs, meta = [], []
    for r in range(n_repeats):
        if groups is not None:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
            splits = splitter.split(X, y, groups)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
            splits = splitter.split(X, y)
        for tr, te in splits:
            jobs.append(delayed(_fit_predict)(pipeline, X.iloc[tr], y.iloc[tr], X.iloc[te]))
            meta.append((r, te))
    results = Parallel(n_jobs=n_jobs)(jobs)
    fold_aucs = []
    for (r, te), proba in zip(meta, results):
        oof[r, te] = proba
        fold_aucs.append(float(roc_auc_score(y.iloc[te], proba)))
    return oof, fold_aucs


def cluster_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    statistic,
    n_boot: int = 1000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Point estimate and 95% CI of ``statistic(y, p)`` resampling whole companies."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    values = []
    for _ in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([members[g] for g in chosen])
        if len(np.unique(y[idx])) < 2:
            continue
        values.append(statistic(y[idx], p[idx]))
    point = statistic(y, p)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(point), float(lo), float(hi)


# ----------------------------------------------------------- prioritization impact


def gain_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Decile table: conversion rate, lift and cumulative share of conversions captured."""
    order = np.argsort(-p, kind="stable")
    y_sorted = y[order]
    chunks = np.array_split(np.arange(len(y)), bins)
    total, base = y.sum(), y.mean()
    rows, cum = [], 0
    for i, chunk in enumerate(chunks, start=1):
        conv = int(y_sorted[chunk].sum())
        cum += conv
        rows.append(
            {
                "decile": i,
                "leads": len(chunk),
                "conversions": conv,
                "conversion_rate": conv / len(chunk),
                "lift": conv / len(chunk) / base,
                "cumulative_capture": cum / total,
            }
        )
    return pd.DataFrame(rows)


def capture_at(y: np.ndarray, p: np.ndarray, fraction: float) -> float:
    """Share of all conversions found when only the top ``fraction`` of leads is worked."""
    k = max(1, int(round(fraction * len(y))))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def incremental_conversions_per_100(y: np.ndarray, p: np.ndarray, fraction: float) -> float:
    """Extra conversions per 100 leads received vs working a random ``fraction`` of leads."""
    return (capture_at(y, p, fraction) - fraction) * y.mean() * 100


def leads_needed_for(y: np.ndarray, p: np.ndarray, target_capture: float) -> float:
    """Smallest share of leads (best-first) that captures ``target_capture`` of conversions."""
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[order]) / y.sum()
    return float((np.searchsorted(cum, target_capture) + 1) / len(y))


def pareto_table(df: pd.DataFrame, by: str, value_col: str) -> pd.DataFrame:
    """Contribution of each category to ``value_col`` sorted descending, with cumulative share."""
    table = df.groupby(by)[value_col].sum().sort_values(ascending=False).to_frame("value")
    table["share"] = table["value"] / table["value"].sum()
    table["cumulative_share"] = table["share"].cumsum()
    return table.reset_index()


# --------------------------------------------------------------------------- forecast


def forecast_errors(actual: Iterable[float], expected: Iterable[float]) -> Dict[str, float]:
    """MAE, MAPE, WAPE and bias of a forecast series."""
    a, f = np.asarray(list(actual), float), np.asarray(list(expected), float)
    err = f - a
    nonzero = a != 0
    return {
        "mae": float(np.abs(err).mean()),
        "mape": float((np.abs(err[nonzero]) / a[nonzero]).mean()) if nonzero.any() else float("nan"),
        "wape": float(np.abs(err).sum() / a.sum()),
        "bias": float(err.sum() / a.sum()),
    }


def monthly_forecast(df: pd.DataFrame, p: np.ndarray, weight_col: Optional[str] = None) -> pd.DataFrame:
    """Expected vs actual conversions per creation month (optionally weighted)."""
    frame = pd.DataFrame(
        {"month": df["created_at"].dt.to_period("M"), "y": df["converted"].to_numpy(), "p": p}
    )
    if weight_col:
        w = df[weight_col].to_numpy()
        frame["y"], frame["p"] = frame["y"] * w, frame["p"] * w
    out = frame.groupby("month").agg(actual=("y", "sum"), expected=("p", "sum")).reset_index()
    out["leads"] = frame.groupby("month").size().to_numpy()
    return out


def crossfit_platt(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Recalibrate OOF probabilities with Platt scaling fitted on the other folds only."""
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    out = np.zeros_like(p)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in splitter.split(logit, y, groups):
        cal = LogisticRegression(C=1e6).fit(logit[tr], y[tr])
        out[te] = cal.predict_proba(logit[te])[:, 1]
    return out


# -------------------------------------------------------------------- interpretability


def odds_ratio_table(
    df: pd.DataFrame,
    numeric: List[str],
    binary: List[str],
    categorical: List[str],
    group_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Logistic regression odds ratios with 95% CIs and company-clustered standard errors.

    Numeric features are standardized, so an odds ratio is "per +1 SD". Each
    categorical feature is compared against its most frequent level. Returns the
    odds-ratio table and a variance-inflation-factor table for the design matrix.
    """
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    parts = [(df[numeric] - df[numeric].mean()) / df[numeric].std(ddof=0), df[binary].astype(float)]
    reference = {}
    for col in categorical:
        ref = df[col].value_counts().idxmax()
        reference[col] = ref
        dummies = pd.get_dummies(df[col], prefix=col, prefix_sep=": ").astype(float)
        parts.append(dummies.drop(columns=f"{col}: {ref}"))
    X = pd.concat(parts, axis=1)
    X_const = sm.add_constant(X)
    codes = pd.factorize(df[group_col])[0]
    model = sm.Logit(df["converted"], X_const).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": codes}, maxiter=200
    )
    ci = model.conf_int()
    table = pd.DataFrame(
        {
            "feature": model.params.index,
            "odds_ratio": np.exp(model.params.values),
            "ci_low": np.exp(ci[0].values),
            "ci_high": np.exp(ci[1].values),
            "p_value": model.pvalues.values,
        }
    )
    table = table[table["feature"] != "const"].reset_index(drop=True)
    table["reference"] = table["feature"].map(
        lambda f: reference.get(f.split(": ")[0], "") if ": " in f else ""
    )
    vif = pd.DataFrame(
        {"feature": X.columns, "vif": [variance_inflation_factor(X_const.values, i + 1) for i in range(X.shape[1])]}
    )
    return table, vif
