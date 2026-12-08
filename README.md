# LeadScore AI: Lead Prioritization System

[![CI](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/ci.yml)
[![Lint](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/lint.yml/badge.svg)](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/lint.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Estimates how likely a B2B sales lead is to convert and ranks leads into **High**, **Medium** and **Low** priority. It ships a leakage-aware evaluation, a hardened REST API, a Streamlit dashboard, Docker packaging and CI.

> **Status:** proof of concept on a small dataset (300 leads, 94 companies). Predictive power is modest; read the [PDF report](docs/LeadScore_AI_Report.pdf) before drawing business conclusions.

## Table of contents

- [Results](#results)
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

- **Ranking value:** contacting the top 20% of leads by score captures ~31% of conversions (95% CI 25–36%) versus 20% at random (about 5 extra conversions per 100 leads contacted); top-decile lift is 1.53.
- **Monthly forecast:** expected conversions per month have a MAPE of ~21% (WAPE 18%), about the same as always predicting the average (23%). Treat the model as a ranker, not a forecaster.
- **Calibration:** ECE 0.046 for the best model; recalibration did not help.
- **Main caveat:** `days_since_first_touch` carries most of the signal (AUC drops to 0.57 without it) and its timing relative to the outcome is undocumented, so it may leak. The dataset has no cycle time or revenue columns, so revenue figures are a proxy.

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
