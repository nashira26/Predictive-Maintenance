"""Download, load and validate the AI4I 2020 dataset."""

from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from pm.config import (
    CATEGORICAL,
    DATA_FILE,
    DATA_URL,
    FAILURE_MODE_COLUMNS,
    NUMERIC_RAW,
    PLAUSIBLE_RANGES,
    RENAME,
    TARGET,
    TYPES,
)

log = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when the file doesn't look like the AI4I 2020 dataset."""


@dataclass
class ValidationReport:
    rows: int
    failures: int
    # Rows whose machine_failure label disagrees with the failure-mode flags.
    # These are kept (they are part of the published data) but reported.
    label_without_mode: int = 0
    mode_without_label: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def failure_rate(self) -> float:
        return self.failures / self.rows if self.rows else 0.0


def download(dest_dir: str | Path = "data") -> Path:
    """Download the CSV from the UCI repository if it isn't there yet."""
    dest_dir = Path(dest_dir)
    dest = dest_dir / DATA_FILE
    if dest.exists():
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", DATA_URL)
    with urllib.request.urlopen(DATA_URL, timeout=60) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        dest.write_bytes(zf.read(name))
    return dest


def validate(raw: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Check columns, types and value ranges; return a clean, renamed frame.

    Raises DataValidationError for problems that make the data unusable
    (missing columns, wrong types, impossible values, missing values).
    """
    missing = [c for c in RENAME if c not in raw.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")

    df = raw.rename(columns=RENAME)[list(RENAME.values())].copy()

    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise DataValidationError(f"missing values in: {bad}")

    unknown_types = set(df["type"].unique()) - set(TYPES)
    if unknown_types:
        raise DataValidationError(f"unknown product types: {sorted(unknown_types)}")

    for col in NUMERIC_RAW:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"{col} is not numeric")
        lo, hi = PLAUSIBLE_RANGES[col]
        out = ~df[col].between(lo, hi)
        if out.any():
            raise DataValidationError(
                f"{col}: {int(out.sum())} values outside plausible range [{lo}, {hi}]"
            )

    for col in [TARGET, *FAILURE_MODE_COLUMNS]:
        if not df[col].isin([0, 1]).all():
            raise DataValidationError(f"{col} must be 0 or 1")

    if not (df["process_temp_k"] >= df["air_temp_k"]).all():
        raise DataValidationError("process temperature below air temperature")

    any_mode = df[FAILURE_MODE_COLUMNS].any(axis=1)
    report = ValidationReport(
        rows=len(df),
        failures=int(df[TARGET].sum()),
        label_without_mode=int(((df[TARGET] == 1) & ~any_mode).sum()),
        mode_without_label=int(((df[TARGET] == 0) & any_mode).sum()),
    )
    if report.label_without_mode or report.mode_without_label:
        report.notes.append(
            "machine_failure does not always match the failure-mode flags "
            f"({report.label_without_mode} failures with no mode, "
            f"{report.mode_without_label} modes with no failure). "
            "machine_failure is used as the label as published."
        )
    df[CATEGORICAL] = df[CATEGORICAL].astype("category")
    return df, report


def load(path: str | Path) -> tuple[pd.DataFrame, ValidationReport]:
    """Read the CSV and validate it."""
    # utf-8-sig strips the byte-order mark some exports (including the UCI file) start with,
    # which would otherwise turn the first column name into "\ufeffUDI".
    raw = pd.read_csv(path, encoding="utf-8-sig")
    return validate(raw)
