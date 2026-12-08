# LeadScore AI: Lead Prioritization System

[![CI](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/ci.yml)
[![Lint](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/lint.yml/badge.svg)](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/lint.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Estimates how likely a B2B sales lead is to convert and ranks leads into **High**, **Medium** and **Low** priority. It ships a leakage-aware evaluation, a hardened REST API, a Streamlit dashboard, Docker packaging and CI.

![Hand-drawn overview: leads are ranked by score and sales works the list from the top; the top 30% of leads bring 42% of sales](docs/img/overview.png)

> **Status:** proof of concept on a small dataset (300 leads, 94 companies). Predictive power is modest; read the [PDF report](docs/LeadScore_AI_Report.pdf) before drawing business conclusions.

## Table of contents

- [Results](#results)
- [KPIs and business strategy](#kpis-and-business-strategy)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Evaluation methodology](#evaluation-methodology)
- [Security](#security)
- [Data](#data-schema)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [License](#license)

## Results

KPIs, Pareto/gain analysis, calibration, forecast error and the logistic-regression odds-ratio table are in the **[PDF report](docs/LeadScore_AI_Report.pdf)** (regenerate with `make evaluate report`). All numbers below are out-of-fold: every lead is scored by a model that never saw its company.

| Model | Fold AUC (mean ± std) | Pooled OOF AUC (95% company-bootstrap CI) |
|-------|----------------------|-------------------------------------------|
| **Random Forest** (best in this evaluation) | 0.644 ± 0.060 | 0.651 (0.585 – 0.717) |
| CatBoost | 0.629 ± 0.064 | 0.636 (0.570 – 0.705) |
| Gradient Boosting | 0.625 ± 0.076 | 0.636 (0.568 – 0.704) |
| Logistic Regression | 0.571 ± 0.051 | 0.570 (0.498 – 0.633) |

## KPIs and business strategy

A lead score is only worth building if it changes who the sales team calls first. So the KPIs here measure that, not just AUC. Every number comes from out-of-fold predictions (each lead is scored by a model that never saw its company), with 95% intervals from a company-level bootstrap. The base conversion rate is 48%.

| If the team works the top... | Conversions captured | Random order would give | Extra conversions per 100 leads contacted |
|---|---|---|---|
| 10% of leads | 15% (12–20%) | 10% | 2.5 (1.0–4.3) |
| 20% | 31% (25–36%) | 20% | 5.1 (2.2–7.2) |
| 30% | 42% (36–49%) | 30% | 5.9 (3.2–8.5) |
| 50% | 60% (54–67%) | 50% | 5.0 (2.1–8.1) |

Two more ways to read the same thing. Top-decile lift is 1.53. And to reach 50% of all conversions you need to work 36% of the leads (random order: 50%); for 80% you need 73%.

**What this means for a sales team**

- **Use the score to order the queue, not to throw leads away.** The bottom half of the ranking still holds about 40% of conversions. Dropping those leads would cost real revenue, so push them to cheaper channels (nurture emails, light follow-up) instead of ignoring them.
- **Spend scarce time at the top.** The gain is steepest for the first 30% of leads. Past that, each extra call adds less over random, so that is the natural cut-off for expensive actions like demos and senior-rep calls.
- **Set the cut-off with your own numbers.** Multiply the extra conversions per 100 contacts by your average deal value, and compare it with the cost of 100 contacts. If the first is bigger, contact the next slice. The intervals are wide (300 leads), so treat the table as a range.
- **Prove it with a hold-out before relying on it.** Keep about 10% of incoming leads unscored for a quarter and compare conversion rates. That is the only way to know the lift survives outside this dataset.
- **Do not use it to forecast revenue.** Predicted monthly conversions have a MAPE of about 21% (WAPE 18%, MAE about 2 conversions), no better than always predicting the average (23%). The revenue-weighted version is similar (MAPE 25%). The data has no deal values or cycle times, so any revenue figure here is a proxy.

**Why the lift is modest.** Out-of-fold AUC is 0.65 (0.585–0.717). The model is calibrated (ECE 0.046) but it does not separate leads sharply. Most of the signal sits in `days_since_first_touch`: AUC falls to 0.57 without it, and the dataset does not say when that field was recorded relative to the outcome, so it may leak. Check this in your own CRM before trusting the scores.

**Which factors matter.** The logistic-regression odds-ratio table in the report shows the direction and uncertainty of each feature. Only 5 of 32 coefficients are significant at 5% (without multiple-testing correction), which fits a 300-lead sample. Read them as hints for what to test, not as proof of cause.

The model chosen by `train_model.py` (grouped CV plus Optuna search) can differ from the table; see the metadata saved next to each model.

## Quick start

```bash
git clone https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System.git
cd LeadScore-AI-Lead-Prioritization-System
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install      # pip install -r requirements-dev.txt
make train        # trains, selects by grouped CV, saves a checksummed model in models/
make api          # http://127.0.0.1:8000/docs
make dashboard    # http://localhost:8501
```

Or with Docker (trains once, then serves the API and the dashboard):

```bash
cp .env.example .env     # optionally set LEADSCORE_API_KEY
docker compose up --build
```

Why Streamlit for the front end: it runs next to the Python model with no extra build, deploys to Streamlit Community Cloud or a container, and keeps the API as the single scoring path. Vercel or Cloudflare would need a separate JS front end and a public API, which is more than a project this size needs.

## Usage

```python
from src.scoring.lead_scorer import LeadScorer
scorer = LeadScorer(model_name)           # a saved, checksum-verified model
print(scorer.score_lead(lead))            # lead: dict with the columns in the data schema
```

REST API (set `LEADSCORE_API_KEY` to require an `X-API-Key` header):

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | Liveness and model count |
| `POST /score/lead` | Score one lead (strict validation, 422 on bad input) |
| `POST /score/batch` | Score 1–1000 leads |
| `GET /models`, `GET /models/{name}` | Saved models and metadata |

`python scripts/smoke_test.py` checks a running API end to end.

## Evaluation methodology

- **No test-set selection:** models and the High/Medium/Low thresholds are chosen on out-of-fold training predictions; the held-out fold is only reported.
- **Grouped, stratified CV:** `StratifiedGroupKFold` on `company_group`, so no company appears on both sides of a split; repeated 3x with company-level cluster bootstrap CIs.
- **Leakage checks:** plain vs grouped CV, an ablation without `days_since_first_touch`, and an expanding-window temporal backtest (train on the past, test on the future).
- **Stateless feature engineering; preprocessing fitted inside CV folds.**

Reproduce everything: `make evaluate report` (writes `outputs/evaluation/` and the PDF).

## Security

Red-team tests ([`tests/test_red_team.py`](tests/test_red_team.py)) cover injection payloads, nonsense numbers (NaN/inf/bool), malformed JSON, oversized batches, path traversal, pickle/joblib code execution, tampered models, CORS and API-key enforcement. Models are SHA-256 verified before loading. See [SECURITY.md](SECURITY.md).

## CI/CD

| Workflow | What it does |
|----------|--------------|
| `lint.yml` | ruff |
| `ci.yml` | pytest + coverage on Python 3.10/3.12, bandit, pip-audit, Docker build + compose smoke test |
| `docker-publish.yml` | Publishes the image to GHCR on `v*` tags |
| Dependabot | Weekly pip, Actions and Docker updates |

## Data schema

Columns, with their meaning in English. Field names are in Portuguese because they come from the original CRM export. Allowed ranges and categories live in [`src/core/constants.py`](src/core/constants.py).

| Column | Type | Meaning |
|--------|------|---------|
| `lead_id`, `company_group` | id | Lead id and pseudonymous company label (used for grouped cross-validation) |
| `created_at` | date | Lead creation date (shifted in the published data) |
| `segmento` | category | Industry segment |
| `faturamento_anual_milhoes` | float | Annual revenue, in millions |
| `numero_SKUs` | int | Number of SKUs the company sells |
| `exporta` | 0/1 | Company exports |
| `margem_media_setor` | float | Average margin of the sector (%) |
| `contact_role` | category | Role of the contact person |
| `lead_source` | category | How the lead was acquired |
| `crm_stage` | category | Stage in the sales pipeline |
| `emails_enviados`, `emails_abertos`, `emails_respondidos` | int | Emails sent, opened and replied to |
| `reunioes_realizadas` | int | Meetings held |
| `download_whitepaper` | 0/1 | Downloaded a whitepaper |
| `demo_solicitada` | 0/1 | Requested a demo |
| `problemas_reportados_precificacao` | 0/1 | Reported pricing problems |
| `urgencia_projeto` | 0/1 | Project has urgency |
| `days_since_first_touch` | int | Days since first contact |
| `converted` | 0/1 | Target: the lead became a customer |

Accepted category values (kept in Portuguese as in the data):

| Column | Values |
|--------|--------|
| `segmento` | `Alimentos & Bebidas`, `Químicos & Plásticos`, `Metalurgia`, `Máquinas & Equipamentos`, `Construção Civil`, `Energia & Utilities`, `Bens de Consumo` |
| `contact_role` | `Analista de Precificação`, `Diretor Financeiro (CFO)`, `Diretor de Operações`, `Gerente Comercial`, `Gerente Financeiro`, `Coordenador de Custos` |
| `lead_source` | `Evento Setorial`, `Indicação de Cliente`, `Inbound (Site)`, `Conteúdo Técnico`, `Prospecção Ativa` |
| `crm_stage` | `Novo`, `Qualificado Marketing`, `Qualificado Vendas`, `Proposta`, `Negociação` |

The published `data/leads.csv` is anonymized (pseudonymous company labels, shifted dates); see [`data/DATA_CARD.md`](data/DATA_CARD.md). Put your own raw file in `data/raw/` (git-ignored).

## Project structure

```plaintext
├── app/                    # Streamlit dashboard
├── config/                 # YAML configuration (base, dev, prod, model)
├── data/                   # Anonymized leads.csv + DATA_CARD.md (raw/ is git-ignored)
├── docs/LeadScore_AI_Report.pdf
├── scripts/                # evaluate, build_report, anonymize_dataset, smoke_test
├── src/                    # api, cli, core, data, evaluation, integrations, model, scoring, services
├── tests/                  # unit, integration and red-team tests
├── Dockerfile, docker-compose.yml, Makefile, pyproject.toml
└── requirements.txt, requirements-dev.txt
```

## Configuration

YAML files in [`config/`](config/) are deep-merged (base, environment, model). Environment overrides: `LEADSCORE_ENV`, `LEADSCORE_DATA_PATH`, `LEADSCORE_MODELS_DIR`, `LEADSCORE_API_HOST`, `LEADSCORE_API_PORT`, `LEADSCORE_CORS_ORIGINS`, `LEADSCORE_API_KEY`. Constants (columns, categories, ranges, thresholds) are in [`src/core/constants.py`](src/core/constants.py).

The optional Pipedrive integration reads `PIPEDRIVE_API_TOKEN` and `PIPEDRIVE_WEBHOOK_SECRET` from the environment.

## License

Released under the [MIT License](LICENSE).
