# LeadScore AI: Technical Report

This report summarizes the data analysis, modeling approach and results of the LeadScore AI project. Every number comes from the files in [`outputs/tables/`](../outputs/tables/) and the two notebooks in [`notebooks/`](../notebooks/), so each result can be traced to its source. The training data itself is not distributed with this repository.

## 1. Summary

LeadScore AI predicts whether a B2B sales lead will convert and groups leads into High, Medium and Low priority. On a dataset of 300 leads, the best model (Gradient Boosting) reaches a test AUC of about 0.66 and a test accuracy of about 0.60. It ranks leads slightly better than random order, but the sample is small, the models overfit, and the results are not strong enough for production decisions. The main value of the project so far is the end-to-end pipeline (validation, features, model comparison, CLI and API) and the exploratory findings below.

## 2. Data

- **Size:** 300 leads, 21 raw columns, one row per lead.
- **Target:** `converted` (1 if the lead became a customer). The overall conversion rate is **48.0%** (144 converted, 156 not converted).
- **Features:** company profile (segment, annual revenue, number of SKUs, exports, sector margin), contact profile (role, lead source, CRM stage), engagement (emails sent, opened and replied to, meetings, whitepaper download, demo request) and timing (days since first contact). The full schema is in the [README](../README.md#data-schema).
- **Split:** 80/20 stratified, giving 240 training and 60 test leads. The test conversion rate is 48.3%.
- **Outliers:** the IQR rule (1.5 × IQR) flags 6 outliers in annual revenue (2.0%) and a few in email and meeting counts. Annual revenue is capped before modeling.

## 3. Exploratory analysis

All differences below come from small groups (typically 30 to 60 leads each), so they are indicative, not conclusive.

**Conversion by industry segment**

| Segment | Leads | Conversion rate |
|---------|-------|-----------------|
| Energy and utilities | 41 | 56.1% |
| Chemicals and plastics | 34 | 55.9% |
| Consumer goods | 46 | 50.0% |
| Machinery and equipment | 40 | 47.5% |
| Food and beverages | 47 | 44.7% |
| Construction | 37 | 43.2% |
| Metallurgy | 55 | 41.8% |

**Conversion by contact role.** Operations directors convert most often (69.6% of 46 leads), ahead of sales managers (50.8%, 59 leads), pricing analysts (50.0%, 44 leads) and CFOs (42.9%, 42 leads).

**Conversion by lead source.** Customer referrals (54.8%, 62 leads) and industry events (53.0%, 66 leads) lead, followed by website inbound (48.1%, 54 leads) and technical content (45.2%, 62 leads).

**Sales cycle.** Leads that are worked quickly convert far more often:

| Days since first contact | Leads | Conversion rate |
|--------------------------|-------|-----------------|
| 0 to 30                  | 39    | 74.4%           |
| 31 to 60                 | 36    | 50.0%           |
| 61 to 90                 | 36    | 44.4%           |
| 91 to 180                | 112   | 45.5%           |
| over 180                 | 77    | 39.0%           |

**Statistical tests.** Two-sample Kolmogorov-Smirnov tests compare converted and non-converted leads on 12 numeric features. Only `days_since_first_touch` is significant at the 5% level (KS = 0.167, p = 0.027, Cohen's d = -0.34): converted leads were contacted 24 days earlier on average (109 vs. 132 days). No other feature reaches p < 0.09. With 12 tests and no multiple-comparison correction, even this result should be treated with caution.

Weekday of lead creation shows no clear pattern (conversion between 38.5% on Wednesdays and 53.8% on Fridays, with 35 to 54 leads per day).

## 4. Modeling

**Approach.** Categorical features are one-hot encoded and numeric features are scaled. Engineered features include email open and response rates, a company quality score, a lead quality score and an engagement score. Four models are compared on the held-out test set and with 5-fold cross-validation: Gradient Boosting, Random Forest, CatBoost and Logistic Regression. The best model by test AUC is selected.

**Results**

| Model               | Train AUC | Test AUC | CV AUC (mean ± std) | Overfitting gap |
|---------------------|-----------|----------|---------------------|-----------------|
| Gradient Boosting   | 1.000     | 0.659    | 0.589 ± 0.052       | 0.341           |
| Random Forest       | 0.999     | 0.604    | 0.634 ± 0.068       | 0.395           |
| Logistic Regression | 0.688     | 0.582    | 0.614 ± 0.108       | 0.107           |
| CatBoost            | 1.000     | 0.570    | 0.637 ± 0.043       | 0.431           |

The notebook run reports a test AUC of 0.661 for Gradient Boosting, so small differences between runs are expected. The models rank differently on test AUC and on cross-validated AUC, and the gaps between them are smaller than the standard deviations, so the ranking is not reliable.

**Confusion matrix (Gradient Boosting, 60 test leads, threshold 0.5):** 24 true negatives, 7 false positives, 17 false negatives and 12 true positives, which gives an accuracy of 0.60 (precision 0.63, recall 0.41 for converters).

**Feature importance.** The most important features are `days_since_first_touch` (0.25), `company_quality_score` (0.25), `lead_quality_score` (0.19), `advanced_engagement_score` (0.14) and `email_open_rate` (0.07). Together they account for most of the model's signal. The engineered scores are derived from the raw columns, so their importance partly reflects the same underlying information. Segment and CRM-stage indicators contribute little.

## 5. Prioritization results

Sorting the 60 test leads by predicted score and contacting the top of the list gives a modest improvement over random order (baseline conversion rate: 48%):

| Leads contacted (by score) | Leads | Conversion rate | Conversions captured | Lift |
|----------------------------|-------|-----------------|----------------------|------|
| Top 10%                    | 6     | 66.7%           | 13.8%                | 1.38 |
| Top 20%                    | 12    | 66.7%           | 27.6%                | 1.38 |
| Top 40%                    | 24    | 62.5%           | 51.7%                | 1.29 |
| Top 60%                    | 36    | 61.1%           | 75.9%                | 1.26 |

**Choosing a threshold.** Threshold analysis on the test set shows the usual trade-off:

| Threshold | Precision | Recall | Share of leads flagged |
|-----------|-----------|--------|------------------------|
| 0.10      | 0.53      | 0.97   | 88%                    |
| 0.40      | 0.64      | 0.48   | 37%                    |
| 0.70      | 0.67      | 0.28   | 20%                    |

A threshold of 0.40 gives the highest business-value score in the analysis. The default priority thresholds in [`config/model_config.yaml`](../config/model_config.yaml) are 0.70 (High) and 0.40 (Medium). At 0.70, High priority covers about 20% of leads and catches 28% of the converters.

## 6. Limitations and next steps

**Limitations**

- Only 60 test leads: one lead moves a metric by more than one percentage point, and cross-validation standard deviations are 0.04 to 0.11 AUC.
- Strong overfitting: near-perfect training AUC for tree-based models against 0.57 to 0.66 on test data.
- Weak signal: apart from lead age, no single raw feature separates converters from non-converters in a statistically convincing way.
- The test set was also used to select the model and the threshold, so reported test results are optimistic.
- The data comes from one source and period, with no out-of-time validation.

**Next steps**

1. Collect more labeled leads, or use repeated cross-validation to get tighter estimates.
2. Regularize the tree models (shallower trees, fewer estimators, stronger subsampling) and compare against a tuned logistic regression.
3. Hold out a separate validation set for threshold selection, and validate on a later time period.
4. Add features that capture the sales process, such as response time and number of touches.
5. Calibrate predicted probabilities before using fixed High, Medium and Low thresholds.
6. Monitor conversion rates by priority group after deployment to check that the ranking holds on new leads.
