# LeadScore AI: Lead Prioritization System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Lint](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/lint.yml/badge.svg)](https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System/actions/workflows/lint.yml)

A machine learning pipeline that estimates how likely a B2B sales lead is to convert and ranks leads into **High**, **Medium** and **Low** priority, so a sales team can spend its time on the most promising prospects. It includes data validation, feature engineering, model training and comparison, a scoring library, a command-line interface and a FastAPI service.

> **Status:** an experimental project built on a small dataset (300 leads). The results below are modest and should be read as a proof of concept, not as production performance. See [Results](#results) and [Limitations](#limitations).

## Table of contents

- [Features](#features)
- [Results](#results)
- [Limitations](#limitations)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Data schema](#data-schema)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [License](#license)

## Features

- **Data validation** of ranges, categories and binary fields before training.
- **Feature engineering**: engagement rates, company and lead quality scores, and time-based features.
- **Model comparison**: Gradient Boosting, Random Forest, CatBoost and Logistic Regression, compared by test AUC, cross-validation and overfitting gap.
- **Priority classification** from the predicted conversion probability (default thresholds: High ≥ 0.70, Medium ≥ 0.40, otherwise Low).
- **Three interfaces**: Python library, CLI and REST API.
- **Reproducible outputs**: plots and tables are stored in [`outputs/`](outputs/).

## Results

Full methodology and analysis: [Technical Report](docs/TECHNICAL_REPORT.md).

Evaluated on a held-out test set of **60 leads** (80/20 stratified split of 300 leads, 48% of which converted). Source: [`outputs/tables/model_performance/`](outputs/tables/model_performance/) and [`notebooks/2_model_development.ipynb`](notebooks/2_model_development.ipynb).

| Model               | Test AUC | CV AUC (mean ± std, 5 folds) | Overfitting gap (train − test AUC) |
|---------------------|----------|------------------------------|------------------------------------|
| **Gradient Boosting** | **0.659** | 0.589 ± 0.052              | 0.341                              |
| Random Forest       | 0.604    | 0.634 ± 0.068                | 0.395                              |
| Logistic Regression | 0.582    | 0.614 ± 0.108                | 0.107                              |
| CatBoost            | 0.570    | 0.637 ± 0.043                | 0.431                              |

Gradient Boosting is the selected model. Test accuracy is about 0.60. The notebook reports a test AUC of 0.661 for the same model, so expect small differences between runs.

**Ranking leads.** Sorting the test leads by predicted score gives a modest lift over random ordering (the baseline conversion rate is 48%):

| Leads contacted (by score) | Conversion rate | Conversions captured | Lift |
|----------------------------|-----------------|----------------------|------|
| Top 10%                    | 66.7%           | 13.8%                | 1.38 |
| Top 20%                    | 66.7%           | 27.6%                | 1.38 |
| Top 40%                    | 62.5%           | 51.7%                | 1.29 |
| Top 60%                    | 61.1%           | 75.9%                | 1.26 |

Most important features: `days_since_first_touch`, `company_quality_score`, `lead_quality_score`, `advanced_engagement_score` and `email_open_rate`. See the [feature importance plot](outputs/plots/model_evaluation/feature_importance.png), the [model comparison plot](outputs/plots/model_evaluation/model_performance_comparison.png) and the [segment analysis](outputs/plots/business_dashboards/segment_analysis.png).

## Limitations

- **Small sample.** With 300 leads and a 60-lead test set, every metric has wide uncertainty (cross-validation standard deviations are 0.04 to 0.11 AUC).
- **Overfitting.** Tree-based models reach a near-perfect training AUC but only about 0.60 to 0.66 on test data. More data, stronger regularization or simpler models are needed before relying on the scores.
- **Modest ranking power.** A test AUC near 0.66 means the model separates converters from non-converters only slightly better than chance.
- **Data not included.** The training data is not distributed with this repository, so the pipeline cannot be run end to end without your own dataset in the [expected format](#data-schema).
- **Language of the schema.** Column names and category values come from a Portuguese-language CRM, so they are kept as is (see the [data schema](#data-schema)).

## Getting started

### Prerequisites

- Python 3.9 or newer
- `pip`

### Installation

```bash
git clone https://github.com/LucasTramonte/LeadScore-AI-Lead-Prioritization-System.git
cd LeadScore-AI-Lead-Prioritization-System

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

Place your dataset at `data/raw/data.xlsx` (the loader reads the second sheet by default). The columns are described in the [data schema](#data-schema). Data files are ignored by Git.

## Usage

### Train a model

```bash
python train_model.py
```

Trained models are saved under `models/`.

### Score leads from Python

```bash
python test_scoring.py
```

### Command-line interface

```bash
python -m src.cli.main train --data data/raw/data.xlsx
python -m src.cli.main list
python -m src.cli.main score --model <model_name> --input leads.xlsx --output results.xlsx
python -m src.cli.main --help        # evaluate, info, validate, export
```

### REST API

```bash
python -m src.api.main
# API:  http://localhost:8000
# Docs: http://localhost:8000/docs
```

| Method | Endpoint             | Description                     |
|--------|----------------------|---------------------------------|
| GET    | `/health`            | Service health and model count  |
| POST   | `/score/lead`        | Score a single lead             |
| POST   | `/score/batch`       | Score several leads at once     |
| GET    | `/models`            | List available models           |
| GET    | `/models/{name}`     | Details of one model            |

Example request:

```python
import requests

lead = {
    "segmento": "Energia & Utilities",
    "faturamento_anual_milhoes": 50.5,
    "numero_SKUs": 120,
    "exporta": 1,
    "margem_media_setor": 15.0,
    "contact_role": "Diretor Financeiro (CFO)",
    "lead_source": "Evento Setorial",
    "crm_stage": "Qualificado Vendas",
    "emails_enviados": 5,
    "emails_abertos": 3,
    "emails_respondidos": 1,
    "reunioes_realizadas": 2,
    "download_whitepaper": 1,
    "demo_solicitada": 1,
    "problemas_reportados_precificacao": 1,
    "urgencia_projeto": 1,
    "days_since_first_touch": 15,
}

result = requests.post("http://localhost:8000/score/lead", json=lead).json()
print(result["priority"], f"{result['conversion_probability']:.1%}")
```

## Data schema

The expected columns, with their meaning in English. Field names are in Portuguese because they come from the original CRM export.

| Column | Type | Meaning |
|--------|------|---------|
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

| Column | Values (English meaning) |
|--------|--------------------------|
| `segmento` | `Alimentos & Bebidas` (food and beverages), `Químicos & Plásticos` (chemicals and plastics), `Metalurgia` (metallurgy), `Máquinas & Equipamentos` (machinery and equipment), `Construção Civil` (construction), `Energia & Utilities` (energy and utilities), `Bens de Consumo` (consumer goods) |
| `contact_role` | `Analista de Preços` (pricing analyst), `Diretor Financeiro (CFO)`, `Diretor de Operações` (operations director), `Gerente Financeiro` (finance manager), `Coordenador de Custos` (cost coordinator) |
| `lead_source` | `Evento Setorial` (industry event), `Indicação de Cliente` (customer referral), `Inbound (Site)` (website inbound), `Prospecção Ativa` (outbound prospecting) |
| `crm_stage` | `Novo` (new), `Qualificado Marketing` (marketing qualified), `Qualificado Vendas` (sales qualified), `Proposta` (proposal), `Negociação` (negotiation) |

## Project structure

```plaintext
LeadScore-AI-Lead-Prioritization-System/
├── config/                 # YAML configuration (base, dev, prod, model)
├── docs/
│   └── TECHNICAL_REPORT.md # Analysis, modeling and results
├── notebooks/
│   ├── 1_data_exploration.ipynb
│   └── 2_model_development.ipynb
├── outputs/
│   ├── plots/              # Exploration, correlation and model-evaluation figures
│   └── tables/             # Metrics and analysis tables (CSV and XLSX)
├── src/
│   ├── api/                # FastAPI service
│   ├── cli/                # Command-line interface
│   ├── core/               # Configuration management
│   ├── data/               # Loading, validation and feature engineering
│   ├── integrations/       # Pipedrive CRM client and webhook handler
│   ├── model/              # Training, evaluation and persistence
│   ├── scoring/            # Single and batch lead scoring
│   └── services/           # Training pipeline orchestration
├── test_scoring.py         # Scoring smoke test
├── train_model.py          # Training entry point
├── requirements.txt
└── LICENSE
```

## Configuration

Settings live in [`config/`](config/). The most relevant ones are in [`config/model_config.yaml`](config/model_config.yaml): model parameters, priority thresholds (`scoring.thresholds`), the validation split and the cross-validation folds.

The optional Pipedrive integration reads its credentials from environment variables, never from files:

| Variable | Purpose |
|----------|---------|
| `PIPEDRIVE_API_TOKEN` | API token for the CRM client |
| `PIPEDRIVE_WEBHOOK_SECRET` | Secret used to verify incoming webhook signatures |

## License

Released under the [MIT License](LICENSE).
