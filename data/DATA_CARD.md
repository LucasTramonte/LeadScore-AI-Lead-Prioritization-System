# Data card: `leads.csv`

## Summary

| | |
|---|---|
| Rows | 300 B2B sales leads (one row per lead) |
| Columns | 22 (identifiers, 17 features, target) |
| Target | `converted` (1 = the lead became a customer; 144 of 300, 48.0%) |
| Period | 12 months of lead creation (dates shifted, see below) |
| Language | Column names and category values are Portuguese, as in the original CRM export |

## Provenance

The leads were supplied as the exercise dataset of a technical assessment from a B2B software company. The company names in the source are generic and recycled (94 distinct names for 300 leads, with different segments and revenues under the same name), which suggests the data is fictional or heavily masked. The source organization is not named in this repository. Do not treat any value here as a statement about a real company.

## Anonymization

Produced by [`scripts/anonymize_dataset.py`](../scripts/anonymize_dataset.py); the original workbook is not in the repository.

- Company names and original ids are removed.
- Each company is replaced by a random label (`company_group`, 94 groups). It preserves which leads share a company, which the evaluation needs to avoid train/test leakage.
- `lead_id` is a random sequential id and the row order is shuffled.
- `created_at` is shifted by one constant, undisclosed number of days: intervals and month order are kept, calendar dates are not.
- Free text and the assessment brief are not included.

Residual risk: with only 300 rows, combinations of the four categorical columns can be unique (the smallest combination has 1 lead), so the file offers no k-anonymity guarantee on its own. That is acceptable only because the content looks fictional and carries no personal data. If real customer data is ever used, apply stronger controls.

## Columns

| Column | Meaning |
|---|---|
| `lead_id`, `company_group` | pseudonymous identifiers |
| `created_at` | lead creation date (shifted) |
| `segmento` | industry segment |
| `faturamento_anual_milhoes` | estimated annual revenue of the **lead's company**, in millions of R$ (not a deal value) |
| `numero_SKUs`, `exporta`, `margem_media_setor` | portfolio size, exports (0/1), typical sector margin (%) |
| `contact_role`, `lead_source`, `crm_stage` | contact's role, acquisition channel, funnel stage |
| `emails_enviados`, `emails_abertos`, `emails_respondidos`, `reunioes_realizadas` | engagement counts |
| `download_whitepaper`, `demo_solicitada`, `problemas_reportados_precificacao`, `urgencia_projeto` | 0/1 signals |
| `days_since_first_touch` | contact recency in days |
| `converted` | target |

## Cleaning applied

- In the original workbook, Excel had converted some revenue values such as `11.6` into dates (180 of 300 cells). They are repaired as `day + month / 10` (see `repair_excel_decimal`).

## Known limitations

- No close date and no deal value: cycle time and realized revenue cannot be computed.
- The reference date of `days_since_first_touch` is not documented and does not equal a single snapshot date. If it was measured after the outcome, it would leak the target; the report tests the model with and without it.
- Small sample: every estimate has wide uncertainty.

## Intended use

Demonstrating a lead-prioritization pipeline and its evaluation. Not for decisions about real customers.
