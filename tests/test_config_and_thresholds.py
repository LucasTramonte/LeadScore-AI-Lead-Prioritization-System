import numpy as np

from src.core import constants
from src.core.config_manager import ConfigManager
from src.model.model_trainer import ModelTrainer


def test_model_config_is_merged_not_replaced(monkeypatch):
    monkeypatch.delenv("LEADSCORE_MODELS_DIR", raising=False)
    cfg = ConfigManager(config_dir="config", environment="dev")
    assert cfg.get("model.random_state") == 42           # from base_config.yaml
    assert cfg.get("model.models_dir") == "models"        # not lost to model_config.yaml
    assert cfg.get("scoring.thresholds.high") == constants.DEFAULT_THRESHOLD_HIGH


def test_environment_overrides_are_typed(monkeypatch):
    monkeypatch.setenv("LEADSCORE_API_PORT", "9000")
    monkeypatch.setenv("LEADSCORE_CORS_ORIGINS", "http://a.example, http://b.example")
    cfg = ConfigManager(config_dir="config", environment="dev")
    assert cfg.get("api.port") == 9000
    assert cfg.get("security.allowed_origins") == ["http://a.example", "http://b.example"]


def test_thresholds_are_ordered_and_use_all_three_tiers():
    rng = np.random.default_rng(0)
    proba = rng.uniform(0, 1, 600)
    y = rng.binomial(1, proba)                            # well calibrated
    high, medium = ModelTrainer().optimize_thresholds(y, proba)
    assert 0 < medium < high < 1
    assert (proba >= high).any() and ((proba >= medium) & (proba < high)).any() and (proba < medium).any()
    # The old search always returned medium = 0.10, which flagged almost every lead.
    assert medium > 0.15


def test_thresholds_fall_back_to_defaults_without_signal():
    proba = np.full(100, 0.5)
    y = np.zeros(100, dtype=int)
    assert ModelTrainer().optimize_thresholds(y, proba) == (
        constants.DEFAULT_THRESHOLD_HIGH,
        constants.DEFAULT_THRESHOLD_MEDIUM,
    )
