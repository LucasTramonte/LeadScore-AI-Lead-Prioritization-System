import hashlib
import re
from datetime import datetime

import pytest

from src.core import constants
from src.data.data_loader import DataLoader, repair_excel_decimal
from tests.conftest import DATA_DIR
from src.data.data_validator import DataValidator


def test_required_columns_are_the_union_of_feature_groups():
    groups = constants.NUMERIC_FEATURES + constants.BINARY_FEATURES + constants.CATEGORICAL_FEATURES
    assert sorted(constants.REQUIRED_COLUMNS) == sorted(groups)
    assert len(set(constants.REQUIRED_COLUMNS)) == len(constants.REQUIRED_COLUMNS)


def test_categories_have_no_duplicates():
    for column, values in constants.CATEGORICAL_VALUES.items():
        assert values and len(values) == len(set(values)), column


@pytest.mark.parametrize(
    "value, expected",
    [
        (datetime(2025, 6, 11), 11.6),   # Excel read "11.6" as 11 June
        (datetime(2025, 1, 14), 14.1),
        ("41.5", 41.5),
        (24.35, 24.35),
    ],
)
def test_repair_excel_decimal(value, expected):
    assert repair_excel_decimal(value) == pytest.approx(expected)


def test_loader_reads_the_committed_dataset():
    df = DataLoader({"path": str(DATA_DIR), "file_name": "leads.csv"}).load_default_data()
    assert len(df) == 300 and df["converted"].isin([0, 1]).all()
    assert df["faturamento_anual_milhoes"].dtype.kind == "f"


def test_dataset_has_no_direct_identifiers(sample_df):
    assert "company_name" not in sample_df.columns and "company_id" not in sample_df.columns
    text = sample_df.astype(str).apply(lambda col: col.str.lower()).to_numpy().ravel()
    assert not any("ltda" in cell for cell in text)
    # Hashed blocklist: the source organisation must not appear in the published data.
    blocked = {"46d0223c6336b313dd57ddba6e746b800b77049c5a69ac3c3c4174975058c112"}
    tokens = {tok for cell in text for tok in re.findall(r"[a-z0-9]+", cell)}
    assert not any(hashlib.sha256(tok.encode()).hexdigest() in blocked for tok in tokens)


def test_validator_accepts_the_dataset(sample_df):
    is_valid, errors = DataValidator().validate_all(sample_df)
    assert is_valid, errors


def test_validator_flags_missing_column(sample_df):
    is_valid, errors = DataValidator().validate_all(sample_df.drop(columns=["segmento"]))
    assert not is_valid and errors["schema"]


def test_validator_flags_unknown_category_and_negative_value(sample_df):
    bad = sample_df.copy()
    bad.loc[0, "segmento"] = "Not a segment"
    bad.loc[1, "emails_abertos"] = -3
    is_valid, errors = DataValidator().validate_all(bad)
    assert not is_valid
    assert errors["categorical"] and errors["ranges"]
