"""Single source of truth for the lead data schema and scoring constants.

Column names and category values come from the original Portuguese-language CRM
export and are kept as is. Everything else in the code base should import them
from here instead of repeating string literals.
"""

from typing import Dict, List

# --- Target and identifiers -------------------------------------------------
TARGET_COLUMN = "converted"
GROUP_COLUMN = "company_group"          # pseudonymous company label; used for grouped CV
ID_COLUMNS: List[str] = ["lead_id", GROUP_COLUMN]
DATE_COLUMN = "created_at"

# --- Feature columns --------------------------------------------------------
NUMERIC_FEATURES: List[str] = [
    "faturamento_anual_milhoes",
    "numero_SKUs",
    "margem_media_setor",
    "emails_enviados",
    "emails_abertos",
    "emails_respondidos",
    "reunioes_realizadas",
    "days_since_first_touch",
]

BINARY_FEATURES: List[str] = [
    "exporta",
    "download_whitepaper",
    "demo_solicitada",
    "problemas_reportados_precificacao",
    "urgencia_projeto",
]

CATEGORICAL_FEATURES: List[str] = ["segmento", "contact_role", "lead_source", "crm_stage"]

# Columns a lead must provide to be scored (same order the API schema uses).
REQUIRED_COLUMNS: List[str] = [
    "segmento",
    "faturamento_anual_milhoes",
    "numero_SKUs",
    "exporta",
    "margem_media_setor",
    "contact_role",
    "lead_source",
    "crm_stage",
    "emails_enviados",
    "emails_abertos",
    "emails_respondidos",
    "reunioes_realizadas",
    "download_whitepaper",
    "demo_solicitada",
    "problemas_reportados_precificacao",
    "urgencia_projeto",
    "days_since_first_touch",
]

# --- Allowed category values (Portuguese, as in the CRM) --------------------
SEGMENTS: List[str] = [
    "Alimentos & Bebidas",
    "Químicos & Plásticos",
    "Metalurgia",
    "Máquinas & Equipamentos",
    "Construção Civil",
    "Energia & Utilities",
    "Bens de Consumo",
]
CONTACT_ROLES: List[str] = [
    "Analista de Precificação",
    "Diretor Financeiro (CFO)",
    "Diretor de Operações",
    "Gerente Comercial",
    "Gerente Financeiro",
    "Coordenador de Custos",
]
LEAD_SOURCES: List[str] = [
    "Evento Setorial",
    "Indicação de Cliente",
    "Inbound (Site)",
    "Conteúdo Técnico",
    "Prospecção Ativa",
]
CRM_STAGES: List[str] = [
    "Novo",
    "Qualificado Marketing",
    "Qualificado Vendas",
    "Proposta",
    "Negociação",
]

CATEGORICAL_VALUES: Dict[str, List[str]] = {
    "segmento": SEGMENTS,
    "contact_role": CONTACT_ROLES,
    "lead_source": LEAD_SOURCES,
    "crm_stage": CRM_STAGES,
}

# --- Numeric validation ranges ----------------------------------------------
NUMERIC_RANGES: Dict[str, Dict[str, float]] = {
    "faturamento_anual_milhoes": {"min": 0, "max": 1000},
    "numero_SKUs": {"min": 0, "max": 10000},
    "margem_media_setor": {"min": 0, "max": 100},
    "emails_enviados": {"min": 0, "max": 100},
    "emails_abertos": {"min": 0, "max": 100},
    "emails_respondidos": {"min": 0, "max": 100},
    "reunioes_realizadas": {"min": 0, "max": 50},
    "days_since_first_touch": {"min": 0, "max": 1000},
}

# --- Scoring ----------------------------------------------------------------
PRIORITY_HIGH = "High"
PRIORITY_MEDIUM = "Medium"
PRIORITY_LOW = "Low"
PRIORITY_LEVELS: List[str] = [PRIORITY_HIGH, PRIORITY_MEDIUM, PRIORITY_LOW]

# Default probability cut-offs; overridable in config/model_config.yaml.
DEFAULT_THRESHOLD_HIGH = 0.7
DEFAULT_THRESHOLD_MEDIUM = 0.4

# --- Environment ------------------------------------------------------------
ENV_VAR_ENVIRONMENT = "LEADSCORE_ENV"
