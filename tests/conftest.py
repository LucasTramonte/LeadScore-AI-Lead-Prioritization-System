"""Shared fixtures. Tests use the anonymized dataset committed in data/leads.csv."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
DATA_DIR = ROOT / "data"

# Point the app at a throwaway workspace BEFORE any `src` import creates the global config.
_WORKSPACE = Path(tempfile.mkdtemp(prefix="leadscore-tests-"))
os.environ["LEADSCORE_ENV"] = "dev"
os.environ["LEADSCORE_DATA_PATH"] = str(DATA_DIR)
os.environ["LEADSCORE_MODELS_DIR"] = str(_WORKSPACE / "models")
os.environ.pop("LEADSCORE_API_KEY", None)

import pandas as pd  # noqa: E402


@pytest.fixture(scope="session")
def sample_df():
    return pd.read_csv(DATA_DIR / "leads.csv", encoding="utf-8", parse_dates=["created_at"])


@pytest.fixture(scope="session")
def valid_lead():
    return {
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


@pytest.fixture(scope="session")
def trained_model():
    """Train one model on the committed dataset (few tuning trials) and return the results."""
    from src.core.config_manager import get_config
    from src.services.training_service import TrainingService

    service = TrainingService(get_config())
    return service.run_training_pipeline(n_trials=2)
