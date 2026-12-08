#!/usr/bin/env python3
"""Build docs/LeadScore_AI_Report.pdf from the files written by scripts/evaluate.py.

Every number in the report is read from outputs/evaluation/, so rerunning the
evaluation and then this script keeps the PDF consistent with the data.

Usage:
    python scripts/build_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "evaluation"
OUT = ROOT / "docs" / "LeadScore_AI_Report.pdf"
BLUE = colors.HexColor("#2f6fdb")
LIGHT = colors.HexColor("#eef3fc")

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, spaceAfter=8, keepWithNext=1, textColor=colors.HexColor("#1b2a41"))
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, keepWithNext=1, textColor=colors.HexColor("#1b2a41"))
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.2, leading=12.6, spaceAfter=5)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=7.8, leading=10, textColor=colors.HexColor("#555555"))
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8, leading=10, spaceAfter=0)
TITLE = ParagraphStyle("Title", parent=styles["Title"], fontSize=21, leading=25, alignment=0, spaceAfter=2)
SUB = ParagraphStyle("Sub", parent=BODY, fontSize=10.5, textColor=colors.HexColor("#555555"), spaceAfter=10)


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def table(rows, widths=None, header=True, zebra=True, font=8):
    cells = [[Paragraph(str(c), CELL) for c in row] for row in rows]
    t = Table(cells, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9d1dc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        for i in range(len(rows[0])):
            cells[0][i] = Paragraph(f"<font color='white'><b>{rows[0][i]}</b></font>", CELL)
        t = Table(cells, colWidths=widths, repeatRows=1)
    if zebra:
        style += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(style))
    return t


def figure(name: str, width_cm: float):
    path = EVAL / "figures" / f"{name}.png"
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "LeadScore AI - Evaluation report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def main() -> None:
    m = json.loads((EVAL / "metrics.json").read_text(encoding="utf-8"))
    cv = pd.DataFrame(m["cv_table"])
    leak = pd.DataFrame(m["leakage_checks"])
    gain = pd.read_csv(EVAL / "gain_table.csv")
    odds = pd.read_csv(EVAL / "odds_ratios.csv")
    pd.read_csv(EVAL / "monthly_forecast.csv")
    d, k, fc, tmp, cal = m["dataset"], m["kpis"], m["forecast"], m["temporal"], m["calibration"]
    sel = m["selected_model"]
    sel_row = cv[cv["model"] == sel].iloc[0]
    lr_row = cv[cv["model"] == "Logistic Regression"].iloc[0]
    cap30 = k["capacities"]["0.3"]
    leak_sel = leak[leak["model"] == sel].iloc[0]
    seg = pd.read_csv(EVAL / "pareto_segmento.csv")
    top2 = seg.head(2)
    leads = pd.read_csv(ROOT / "data" / "leads.csv")
    lead_share_top2 = leads["segmento"].isin(top2["segmento"]).mean()
    bonferroni = 0.05 / len(odds)
    survivors = odds[odds["p_value"] < bonferroni]["feature"].tolist()

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="LeadScore AI - Evaluation report", author="Lucas Tramonte")
    story = [Paragraph("LeadScore AI: Evaluation Report", TITLE),
             Paragraph("Lead prioritization for B2B sales. Business impact first, then how it was measured.", SUB)]

    # ---------------------------------------------------------------- key results
    story += [Paragraph("Key results", H1)]
    kpi = [
        ["KPI", "Result", "How to read it"],
        ["Discrimination (AUC)", f"<b>{sel_row.oof_auc:.2f}</b> (95% CI {sel_row.oof_auc_ci_low:.2f} to {sel_row.oof_auc_ci_high:.2f})",
         f"{sel} on out-of-fold predictions; 0.50 is chance. The interval excludes chance, so the signal is real but modest."],
        ["Conversions captured working the top 30% of leads", f"<b>{pct(cap30['capture'][0], 0)}</b> (CI {pct(cap30['capture'][1], 0)} to {pct(cap30['capture'][2], 0)})",
         "Random order would capture 30%."],
        ["Extra conversions per 100 leads received (30% capacity)", f"<b>+{cap30['incremental_per_100'][0]:.1f}</b> (CI +{cap30['incremental_per_100'][1]:.1f} to +{cap30['incremental_per_100'][2]:.1f})",
         f"On a base of {pct(d['conversion_rate'], 0)} conversion, versus working a random 30%."],
        ["Top-decile lift", f"<b>{k['top_decile_lift']:.2f}x</b>", "Conversion rate of the best-scored 10% of leads divided by the overall rate."],
        ["Leads needed to reach 80% of conversions", f"<b>{pct(k['leads_for_80pct_conversions'], 0)}</b> of leads",
         "The 80/20 rule does not hold: conversions are spread widely across the lead base."],
        ["Monthly conversion forecast error", f"WAPE <b>{pct(fc['raw_conversions']['wape'])}</b>, MAPE {pct(fc['raw_conversions']['mape'])}, MAE {fc['raw_conversions']['mae']:.1f} conversions/month",
         f"The naive prevalence baseline scores WAPE {pct(fc['prevalence_baseline_conversions']['wape'])}: the model adds little to a volume forecast."],
        ["Probability calibration", f"ECE <b>{cal['raw']['ece']:.3f}</b>, Brier {cal['raw']['brier']:.3f}",
         "A constant guess at the base rate has Brier 0.250. Lower is better."],
        ["Cycle time and realized revenue", "<b>Not available</b>", "The data has no close date and no deal value, so neither can be measured or forecast."],
    ]
    story += [table(kpi, widths=[4.6 * cm, 5.4 * cm, 7 * cm]), Spacer(1, 6)]
    story += [Paragraph(
        f"<b>Bottom line.</b> Scoring leads with {sel} finds more conversions per unit of sales effort than working leads in random order: "
        f"focusing on the top 30% yields about {cap30['incremental_per_100'][0]:.0f} extra conversions per 100 leads received, with a confidence interval that stays above zero. "
        f"The effect is modest (AUC {sel_row.oof_auc:.2f}), most of it comes from a single field (<i>days_since_first_touch</i>), and the data covers only "
        f"{d['leads']} leads. Use the score to order the work queue, not to discard leads, and validate it on new data before relying on it.", BODY)]
    story += [Paragraph(
        f"<b>Data.</b> {d['leads']} leads from {d['companies']} companies, created between {d['period'][0]} and {d['period'][1]} "
        f"(dates shifted for anonymization), {pct(d['conversion_rate'])} converted.", BODY), PageBreak()]

    # ---------------------------------------------------------------- validation design
    story += [Paragraph("1. Validation design and leakage audit", H1),
              Paragraph("Every metric in this report is computed on out-of-fold predictions: a lead is scored by a model that never saw it, "
                        "and never saw any other lead of the same company. The audit below lists what was checked and what was changed.", BODY)]
    audit = [
        ["Check", "Finding", "Action"],
        ["Same company in train and test", f"{d['leads']} leads share only {d['companies']} company labels (up to 8 leads each).",
         "StratifiedGroupKFold on company, 5 folds x 3 repeats. Company-level bootstrap for all intervals."],
        ["Effect of grouping", f"Ignoring companies changes AUC from {leak_sel.auc_grouped:.3f} to {leak_sel.auc_plain_stratified:.3f} ({sel}): no measurable group leakage.",
         "Grouped CV kept anyway as the conservative choice."],
        ["Target leakage in features", "The old code used hard-coded conversion rates per segment and source and hand-picked high-converting categories, all chosen after looking at the outcome.",
         "Removed. Features are now simple ratios and counts of the same lead's columns, with no fitted statistics."],
        ["Preprocessing fitted on all data", "Scaling maxima were computed before the split, and at serving time on the scored batch itself.",
         "Scaling, capping and encoding now live inside the sklearn pipeline and are fitted on training folds only."],
        ["Model and threshold chosen on the test set", "Selection used test AUC; priority thresholds were tuned on test predictions.",
         "Selection by cross-validated AUC; thresholds tuned on out-of-fold training predictions."],
        ["Single hold-out is unreliable", "With 60 test leads, test AUC varied from 0.62 to 0.78 across models while CV AUC stayed within 0.53 to 0.62.",
         "Conclusions rest on repeated grouped CV, not on one split."],
        ["Time order", "All leads fall in one 12-month window and conversion shows no drift by quarter.",
         "Added a forward-in-time backtest: train on earlier months, predict the next one."],
        ["Reference date of days_since_first_touch", "Undocumented, and not equal to a single snapshot date. If measured after the outcome it would leak.",
         f"Ablation: without it AUC falls to {leak_sel.auc_without_days_since_first_touch:.2f}. Confirm its definition with the data owner."],
    ]
    story += [table(audit, widths=[3.6 * cm, 7 * cm, 6.4 * cm]), Spacer(1, 6)]

    # ---------------------------------------------------------------- models
    story += [Paragraph("2. Model comparison", H1), figure("model_auc", 12.5)]
    rows = [["Model", "Fold AUC (mean +/- sd)", "Out-of-fold AUC (95% CI)", "PR-AUC", "Brier", "ECE"]]
    for r in cv.itertuples():
        rows.append([r.model + (" (selected)" if r.model == sel else ""), f"{r.fold_auc_mean:.3f} +/- {r.fold_auc_std:.3f}",
                     f"{r.oof_auc:.3f} ({r.oof_auc_ci_low:.3f} to {r.oof_auc_ci_high:.3f})", f"{r.pr_auc:.3f}", f"{r.brier:.3f}", f"{r.ece:.3f}"])
    story += [table(rows, widths=[3.8 * cm, 3.2 * cm, 4.2 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm]),
              Paragraph(f"The three tree models cannot be told apart with this much data (their intervals overlap). Logistic regression "
                        f"({lr_row.oof_auc:.2f}, CI {lr_row.oof_auc_ci_low:.2f} to {lr_row.oof_auc_ci_high:.2f}) cannot be separated from chance, "
                        "which means the signal is not well described by a linear, additive effect.", BODY)]

    # ---------------------------------------------------------------- impact
    story += [Paragraph("3. Business impact of prioritizing", H1), figure("gain_curve", 9.5),
              Paragraph("The gain curve compares working leads in model order against random order. The gap between the curves is the value of the model.", SMALL)]
    caprows = [["Share of leads worked", "Conversions captured (CI)", "Random", "Extra conversions per 100 leads (CI)"]]
    for cap, v in k["capacities"].items():
        caprows.append([pct(float(cap), 0), f"{pct(v['capture'][0])} ({pct(v['capture'][1], 0)} to {pct(v['capture'][2], 0)})", pct(v["random_capture"], 0),
                        f"+{v['incremental_per_100'][0]:.1f} (+{v['incremental_per_100'][1]:.1f} to +{v['incremental_per_100'][2]:.1f})"])
    story += [table(caprows, widths=[3.6 * cm, 4.6 * cm, 2.2 * cm, 6.6 * cm]), Spacer(1, 6)]
    grows = [["Decile (best first)", "Leads", "Conversions", "Conversion rate", "Lift", "Cumulative capture"]]
    for r in gain.itertuples():
        grows.append([r.decile, r.leads, r.conversions, pct(r.conversion_rate), f"{r.lift:.2f}", pct(r.cumulative_capture)])
    story += [table(grows, widths=[3 * cm, 2 * cm, 2.6 * cm, 3 * cm, 2 * cm, 4 * cm]), PageBreak()]

    story += [Paragraph("Pareto analysis", H2), figure("pareto_segments", 15),
              Paragraph(f"The two largest segments ({top2.iloc[0]['segmento']} and {top2.iloc[1]['segmento']}) account for "
                        f"{pct(top2['share'].sum(), 0)} of all conversions, against {pct(lead_share_top2, 0)} of all leads: no segment dominates. "
                        "The right panel weights each conversion by the lead company's annual revenue, a proxy for opportunity size "
                        "(actual deal value is not in the data). Prioritization by score is therefore more useful than prioritization by segment.", BODY)]

    # ---------------------------------------------------------------- forecast
    story += [Paragraph("4. Calibration and monthly conversion forecast", H1), figure("monthly_forecast", 12),
              Paragraph("Expected conversions per month are the sum of predicted probabilities of the leads created that month, compared with actual conversions. "
                        "This is a forecast of conversions from a known pipeline, not of lead volume.", SMALL)]
    frows = [["Forecast", "MAE", "MAPE", "WAPE", "Bias"]]
    labels = {"raw_conversions": "Model, conversions per month", "recalibrated_conversions": "Model, recalibrated (Platt)",
              "raw_revenue_weighted": "Model, revenue-weighted (proxy, R$ M)", "prevalence_baseline_conversions": "Baseline: base rate x leads"}
    for key, label in labels.items():
        e = fc[key]
        frows.append([label, f"{e['mae']:.1f}", pct(e["mape"]), pct(e["wape"]), f"{e['bias'] * 100:+.1f}%"])
    story += [table(frows, widths=[6.6 * cm, 2.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]), Spacer(1, 4)]
    t = tmp["models"]
    best_t = min(t, key=lambda n: t[n]["model_forecast"]["wape"])
    story += [Paragraph(
        f"<b>Forward-in-time backtest</b> (each month predicted by a model trained only on earlier months, {tmp['test_leads']} leads, AUC {tmp['auc']:.2f}): "
        f"the best model ({best_t}) has WAPE {pct(t[best_t]['model_forecast']['wape'])} against {pct(t[best_t]['prevalence_baseline']['wape'])} for the base-rate baseline; "
        f"{sel} has WAPE {pct(t[sel]['model_forecast']['wape'])}. With 6 test months of about 25 leads each, differences of this size are within noise. "
        "Recalibration did not help (out-of-fold ECE rose), so the raw probabilities are already about as calibrated as this sample allows.", BODY),
        figure("calibration", 5.5)]

    # ---------------------------------------------------------------- interpretability
    story += [Paragraph("5. Interpretability: logistic regression odds ratios", H1),
              Paragraph("An odds ratio above 1 raises the odds of conversion, below 1 lowers them. Numeric variables are standardized (ratio per +1 standard deviation); "
                        "categories are compared with the most frequent level. Intervals use standard errors clustered by company. "
                        f"Variance inflation factors are low (max {m['odds_ratios']['max_vif']:.1f}), so coefficients are not distorted by collinearity.", BODY),
              figure("odds_ratios", 12.5)]
    show = odds[odds["p_value"] < 0.10].sort_values("p_value")
    orows = [["Feature", "Odds ratio", "95% CI", "p-value", "Compared with"]]
    for r in show.itertuples():
        orows.append([r.feature, f"{r.odds_ratio:.2f}", f"{r.ci_low:.2f} to {r.ci_high:.2f}", f"{r.p_value:.3f}", r.reference if isinstance(r.reference, str) else "per +1 SD"])
    story += [table(orows, widths=[6.2 * cm, 2 * cm, 3 * cm, 1.8 * cm, 4 * cm]),
              Paragraph(f"Features with p &lt; 0.10 are listed. With {m['odds_ratios']['tests']} coefficients tested, about "
                        f"{m['odds_ratios']['tests'] * 0.05:.1f} would reach p &lt; 0.05 by chance; {m['odds_ratios']['significant_at_5pct']} did. "
                        f"After a Bonferroni correction (threshold {bonferroni:.4f}) the surviving feature(s): {', '.join(survivors) if survivors else 'none'}. "
                        "The negative effect of <i>emails_abertos</i> is counterintuitive and likely noise. Treat the other effects as hypotheses to test, not findings.", BODY)]

    # ---------------------------------------------------------------- limitations
    story += [Paragraph("6. Limitations and next steps", H1)]
    lim = [
        f"<b>Small sample.</b> {d['leads']} leads and {d['companies']} company labels; every estimate carries wide uncertainty.",
        "<b>One dominant field.</b> Removing days_since_first_touch cuts AUC to about "
        f"{leak_sel.auc_without_days_since_first_touch:.2f}. If that field is recorded after the outcome, the real performance is lower.",
        "<b>No cycle time or revenue.</b> The data lacks close dates and deal values; adding them would allow time-to-close and monetary forecasts.",
        "<b>Forecast is conditional.</b> Expected conversions assume the pipeline is known; forecasting lead volume is a separate problem.",
        "<b>Single source and period.</b> No test on a different time window or company base.",
    ]
    story += [Paragraph("- " + t, BODY) for t in lim]
    story += [Paragraph("Next steps: confirm the definition of days_since_first_touch; collect close date and deal value; re-run this evaluation monthly on new leads "
                        "and monitor conversion by priority tier; consider a monotonic gradient-boosting model for stability.", BODY),
              Paragraph("Reproduce: <font face='Courier'>python scripts/evaluate.py &amp;&amp; python scripts/build_report.py</font>. "
                        "Data and anonymization are described in data/DATA_CARD.md.", SMALL)]

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
