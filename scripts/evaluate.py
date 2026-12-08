#!/usr/bin/env python3
"""Run the full evaluation and write tables, figures and metrics to outputs/evaluation/.

Steps: leakage-safe repeated grouped cross-validation, group-leakage check, feature
ablation, temporal backtest, business KPIs (gain, Pareto), calibration, monthly
conversion forecast, and logistic-regression odds ratios.

Usage:
    python scripts/evaluate.py [--repeats 3] [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import constants as c  # noqa: E402
from src.core.config_manager import get_config  # noqa: E402
from src.data.data_loader import DataLoader  # noqa: E402
from src.evaluation import analysis as ev  # noqa: E402
from src.model.model_trainer import ModelTrainer  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "outputs" / "evaluation"
FIG = OUT / "figures"
BLUE, GREEN, GREY, RED = "#2f6fdb", "#14a37f", "#9aa5b1", "#d1495b"
CAPACITIES = [0.1, 0.2, 0.3, 0.5]
NO_DAYS = {"days_since_first_touch", "touchpoints_per_30_days"}


def build_pipeline(trainer: ModelTrainer, estimator, drop: set | None = None) -> Pipeline:
    sets = trainer.feature_engineer.get_final_feature_set()
    if drop:
        sets = {k: [f for f in v if f not in drop] for k, v in sets.items()}
    return Pipeline([("preprocessor", trainer._create_preprocessing_pipeline(sets)), ("classifier", estimator)])


def columns_for(trainer: ModelTrainer, drop: set | None = None) -> list:
    sets = trainer.feature_engineer.get_final_feature_set()
    cols = sum(sets.values(), [])
    return [col for col in cols if not drop or col not in drop]


def model_zoo(trainer: ModelTrainer, quick: bool) -> dict:
    zoo = trainer._get_model_configurations()
    zoo["CatBoost"].set_params(iterations=100 if quick else 200, thread_count=1)
    return zoo


def save_fig(name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=170)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="fewer boosting iterations (smoke run)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = get_config()
    df = DataLoader(cfg.get_data_config()).load_default_data().sort_values("created_at").reset_index(drop=True)
    trainer = ModelTrainer(cfg.to_dict())
    X, y, _ = trainer.prepare_data(df)
    groups = trainer.groups_
    y_arr, g_arr = y.to_numpy(), groups.to_numpy()
    zoo = model_zoo(trainer, args.quick)
    results: dict = {
        "dataset": {
            "leads": int(len(df)),
            "companies": int(groups.nunique()),
            "conversion_rate": float(y.mean()),
            "period": [str(df["created_at"].min().date()), str(df["created_at"].max().date())],
        },
        "cv": {"folds": 5, "repeats": args.repeats},
    }

    # ---- 1. repeated grouped CV for every model -------------------------------------
    oof_store, rows = {}, []
    for name, est in zoo.items():
        print(f"[cv] {name}", flush=True)
        pipe = build_pipeline(trainer, est)
        oof, fold_aucs = ev.repeated_oof(pipe, X, y, groups, n_repeats=args.repeats)
        mean_oof = oof.mean(axis=0)
        point, lo, hi = ev.cluster_bootstrap(y_arr, mean_oof, g_arr, lambda a, b: ev.classification_metrics(a, b)["auc"], 500)
        m = ev.classification_metrics(y_arr, mean_oof)
        oof_store[name] = mean_oof
        rows.append(
            {"model": name, "fold_auc_mean": np.mean(fold_aucs), "fold_auc_std": np.std(fold_aucs),
             "oof_auc": point, "oof_auc_ci_low": lo, "oof_auc_ci_high": hi, **{k: v for k, v in m.items() if k != "auc"}}
        )
    cv = pd.DataFrame(rows).sort_values("fold_auc_mean", ascending=False).reset_index(drop=True)
    cv.to_csv(OUT / "cv_results.csv", index=False)
    selected = cv.loc[0, "model"]
    results["selected_model"] = selected
    results["cv_table"] = cv.to_dict("records")
    p_sel = oof_store[selected]

    # ---- 2. group-leakage check (ignore companies) and feature ablation ------------
    leak_rows = []
    for name in ["Logistic Regression", selected]:
        pipe = build_pipeline(trainer, zoo[name])
        _, plain = ev.repeated_oof(pipe, X, y, None, n_repeats=args.repeats)
        _, grouped = ev.repeated_oof(pipe, X, y, groups, n_repeats=args.repeats)
        no_days = build_pipeline(trainer, zoo[name], NO_DAYS)
        _, ablated = ev.repeated_oof(no_days, X[columns_for(trainer, NO_DAYS)], y, groups, n_repeats=args.repeats)
        leak_rows.append({"model": name, "auc_plain_stratified": np.mean(plain), "auc_grouped": np.mean(grouped),
                          "auc_without_days_since_first_touch": np.mean(ablated)})
    leak = pd.DataFrame(leak_rows)
    leak.to_csv(OUT / "leakage_checks.csv", index=False)
    results["leakage_checks"] = leak.to_dict("records")

    # ---- 3. temporal validation -----------------------------------------------------
    df["month"] = df["created_at"].dt.to_period("M")
    months = sorted(df["month"].unique())
    temporal_rows, temporal_p = [], np.full(len(df), np.nan)
    for m in months[5:]:  # train on at least six months of history
        train, test = df["month"] < m, df["month"] == m
        for name in ["Logistic Regression", selected]:
            model = clone(build_pipeline(trainer, zoo[name])).fit(X[train], y[train])
            p = model.predict_proba(X[test])[:, 1]
            if name == selected:
                temporal_p[test.to_numpy()] = p
            temporal_rows.append({"month": str(m), "model": name, "leads": int(test.sum()),
                                  "actual": int(y[test].sum()), "expected": float(p.sum()),
                                  "prevalence_baseline": float(y[train].mean() * test.sum())})
    temporal = pd.DataFrame(temporal_rows)
    temporal.to_csv(OUT / "temporal_backtest.csv", index=False)
    mask = ~np.isnan(temporal_p)
    results["temporal"] = {
        "test_leads": int(mask.sum()),
        "auc": float(ev.classification_metrics(y_arr[mask], temporal_p[mask])["auc"]),
        "models": {},
    }
    for name, part in temporal.groupby("model"):
        results["temporal"]["models"][name] = {
            "model_forecast": ev.forecast_errors(part["actual"], part["expected"]),
            "prevalence_baseline": ev.forecast_errors(part["actual"], part["prevalence_baseline"]),
        }

    # ---- 4. business KPIs on out-of-fold predictions -------------------------------
    gain = ev.gain_table(y_arr, p_sel)
    gain.to_csv(OUT / "gain_table.csv", index=False)
    kpis = {"capacities": {}}
    for cap in CAPACITIES:
        cap_stat = lambda a, b, cap=cap: ev.capture_at(a, b, cap)  # noqa: E731
        inc_stat = lambda a, b, cap=cap: ev.incremental_conversions_per_100(a, b, cap)  # noqa: E731
        cp = ev.cluster_bootstrap(y_arr, p_sel, g_arr, cap_stat, 500)
        ip = ev.cluster_bootstrap(y_arr, p_sel, g_arr, inc_stat, 500)
        kpis["capacities"][str(cap)] = {"capture": cp, "random_capture": cap, "incremental_per_100": ip}
    kpis["leads_for_50pct_conversions"] = ev.leads_needed_for(y_arr, p_sel, 0.5)
    kpis["leads_for_80pct_conversions"] = ev.leads_needed_for(y_arr, p_sel, 0.8)
    kpis["top_decile_lift"] = float(gain.loc[0, "lift"])
    results["kpis"] = kpis

    # Pareto: where do conversions (and revenue-weighted conversions) come from?
    work = df.copy()
    work["revenue_weighted"] = work["converted"] * work["faturamento_anual_milhoes"]
    for by in ["segmento", "lead_source", "contact_role"]:
        ev.pareto_table(work, by, "converted").to_csv(OUT / f"pareto_{by}.csv", index=False)
    seg_rev = ev.pareto_table(work, "segmento", "revenue_weighted")
    seg_rev.to_csv(OUT / "pareto_segmento_revenue.csv", index=False)

    # ---- 5. calibration and monthly forecast ---------------------------------------
    p_cal = ev.crossfit_platt(y_arr, p_sel, g_arr)
    results["calibration"] = {"raw": ev.classification_metrics(y_arr, p_sel), "recalibrated": ev.classification_metrics(y_arr, p_cal)}
    fc_rows = {}
    for label, p in [("raw", p_sel), ("recalibrated", p_cal)]:
        for weight in [None, "faturamento_anual_milhoes"]:
            table = ev.monthly_forecast(df, p, weight)
            key = f"{label}{'_revenue_weighted' if weight else '_conversions'}"
            fc_rows[key] = ev.forecast_errors(table["actual"], table["expected"])
            if label == "recalibrated" and not weight:
                table.to_csv(OUT / "monthly_forecast.csv", index=False)
                monthly = table
    base = ev.monthly_forecast(df, np.full(len(df), y_arr.mean()))
    fc_rows["prevalence_baseline_conversions"] = ev.forecast_errors(base["actual"], base["expected"])
    results["forecast"] = fc_rows

    # ---- 6. interpretability: logistic regression odds ratios ----------------------
    or_table, vif = ev.odds_ratio_table(
        df, c.NUMERIC_FEATURES, c.BINARY_FEATURES, c.CATEGORICAL_FEATURES, c.GROUP_COLUMN
    )
    or_table.to_csv(OUT / "odds_ratios.csv", index=False)
    vif.to_csv(OUT / "vif.csv", index=False)
    results["odds_ratios"] = {"significant_at_5pct": int((or_table["p_value"] < 0.05).sum()), "tests": int(len(or_table)),
                              "max_vif": float(vif["vif"].max())}

    # ---- figures --------------------------------------------------------------------
    names = cv["model"].tolist()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    err = [cv["oof_auc"] - cv["oof_auc_ci_low"], cv["oof_auc_ci_high"] - cv["oof_auc"]]
    ax.barh(names[::-1], cv["oof_auc"][::-1], xerr=[e[::-1] for e in err], color=[BLUE if n == selected else GREY for n in names[::-1]], capsize=3)
    ax.axvline(0.5, color=RED, ls="--", lw=1)
    ax.text(0.5, len(names) - 0.45, " chance", color=RED, fontsize=8)
    ax.set_xlim(0.35, 0.8); ax.set_xlabel("Out-of-fold AUC (95% CI, company-level bootstrap)")
    ax.spines[["top", "right"]].set_visible(False)
    save_fig("model_auc")

    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.r_[0, np.arange(1, 11) / 10]
    ax.plot(xs, np.r_[0, gain["cumulative_capture"]], color=BLUE, marker="o", label=f"{selected} (out-of-fold)")
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="Random order")
    ax.axhline(0.8, color=RED, ls=":", lw=1)
    ax.text(0.02, 0.82, "80% of conversions", color=RED, fontsize=8)
    ax.set_xlabel("Share of leads worked (best score first)"); ax.set_ylabel("Share of conversions captured")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    save_fig("gain_curve")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, tbl, title in [(axes[0], pd.read_csv(OUT / "pareto_segmento.csv"), "Conversions by segment"),
                           (axes[1], seg_rev, "Revenue-weighted conversions by segment")]:
        ax.bar(range(len(tbl)), tbl["share"] * 100, color=BLUE)
        ax.set_xticks(range(len(tbl))); ax.set_xticklabels([s[:14] for s in tbl["segmento"]], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("% of total"); ax.set_title(title, fontsize=10, loc="left")
        ax2 = ax.twinx(); ax2.plot(range(len(tbl)), tbl["cumulative_share"] * 100, color=RED, marker="o"); ax2.set_ylim(0, 105)
        ax2.set_ylabel("Cumulative %")
    save_fig("pareto_segments")

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for label, p, color in [("raw", p_sel, GREY), ("recalibrated", p_cal, GREEN)]:
        bins = pd.qcut(p, 8, duplicates="drop")
        t = pd.DataFrame({"p": p, "y": y_arr, "b": bins}).groupby("b", observed=True).mean()
        ax.plot(t["p"], t["y"], marker="o", color=color, label=label)
    ax.plot([0, 1], [0, 1], ls="--", color=RED, lw=1)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed conversion rate"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save_fig("calibration")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    labels = [str(m) for m in monthly["month"]]
    ax.plot(labels, monthly["actual"], marker="o", color="black", label="Actual conversions")
    ax.plot(labels, monthly["expected"], marker="s", color=BLUE, label="Expected (sum of recalibrated probabilities)")
    ax.axhline(base["expected"].mean(), color=GREY, ls="--", label="Prevalence baseline")
    ax.set_ylabel("Conversions per month"); ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=45)
    save_fig("monthly_forecast")

    ordered = or_table.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(7, max(4, 0.26 * len(ordered))))
    pos = range(len(ordered))
    ax.errorbar(ordered["odds_ratio"], list(pos), xerr=[ordered["odds_ratio"] - ordered["ci_low"], ordered["ci_high"] - ordered["odds_ratio"]],
                fmt="o", color=BLUE, ecolor=GREY, capsize=2)
    ax.axvline(1, color=RED, ls="--", lw=1); ax.set_xscale("log")
    ax.set_xlim(0.1, 12)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_yticks(list(pos)); ax.set_yticklabels(ordered["feature"], fontsize=7)
    ax.set_xlabel("Odds ratio (log scale, 95% CI, company-clustered)"); ax.spines[["top", "right"]].set_visible(False)
    save_fig("odds_ratios")

    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"Selected model: {selected}")
    print(cv.round(3).to_string(index=False))
    print(leak.round(3).to_string(index=False))
    print(json.dumps({k: results[k] for k in ["kpis", "calibration", "forecast", "temporal"]}, indent=1, default=str)[:3500])


if __name__ == "__main__":
    main()
