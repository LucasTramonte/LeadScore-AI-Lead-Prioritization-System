#!/usr/bin/env python3
"""Create the publishable, anonymized lead dataset from the original export.

The original workbook is not committed (it is git-ignored). This script removes
direct identifiers and keeps only what the analysis needs:

* company names are dropped; companies are replaced by random group labels
  (``company_group``), which preserves the "same company" structure needed for
  group-aware cross-validation;
* lead identifiers are replaced by random sequential ids and the row order is shuffled;
* ``created_at`` is shifted by one constant, undisclosed number of days, which keeps
  every interval and the month-to-month order but not the calendar dates;
* the descriptive "Resumo" sheet is not copied.

Usage:
    python scripts/anonymize_dataset.py data/raw/data.xlsx data/leads.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.core import constants as c  # noqa: E402
from src.data.data_loader import DataLoader  # noqa: E402

SEED = 20240101
QUASI_IDENTIFIERS = ["segmento", "contact_role", "lead_source", "crm_stage"]


def anonymize(raw: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = raw.copy()

    names = df["company_name"].astype(str).str.strip().str.lower()
    unique = names.unique()
    labels = {name: f"G{idx:03d}" for idx, name in zip(rng.permutation(len(unique)), unique)}
    df[c.GROUP_COLUMN] = names.map(labels)

    shift = int(rng.integers(30, 330))
    df[c.DATE_COLUMN] = pd.to_datetime(df[c.DATE_COLUMN]) + pd.Timedelta(days=shift)

    df = df.drop(columns=["company_name", "company_id"])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "lead_id", [f"L{i:04d}" for i in range(1, len(df) + 1)])
    df[c.DATE_COLUMN] = df[c.DATE_COLUMN].dt.strftime("%Y-%m-%d")

    ordered = ["lead_id", c.GROUP_COLUMN, c.DATE_COLUMN] + c.REQUIRED_COLUMNS + [c.TARGET_COLUMN]
    return df[ordered]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="original .xlsx export")
    parser.add_argument("output", help="anonymized .csv to write")
    args = parser.parse_args()

    raw = DataLoader({}).load_excel_data(args.source)
    out = anonymize(raw)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8")

    smallest = out.groupby(QUASI_IDENTIFIERS).size().min()
    print(f"Wrote {len(out)} leads, {out[c.GROUP_COLUMN].nunique()} company groups -> {args.output}")
    print(f"Smallest quasi-identifier combination {QUASI_IDENTIFIERS}: {smallest} lead(s)")


if __name__ == "__main__":
    main()
