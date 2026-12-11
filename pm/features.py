"""Features computed from the raw sensor readings.

All three use only values that are available before a failure, so they are not leakage.
They follow basic physics of a milling process:
- temp_diff_k: process minus air temperature (poor heat dissipation shows as a small gap)
- power_w: mechanical power = torque x angular velocity = torque * rpm * 2*pi / 60
- strain_nm_min: tool wear x torque, a rough measure of accumulated load on the tool
"""

from __future__ import annotations

import math

import pandas as pd

from pm.config import CATEGORICAL, NUMERIC_ENGINEERED, NUMERIC_RAW


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]
    out["power_w"] = out["torque_nm"] * out["rotational_speed_rpm"] * 2 * math.pi / 60
    out["strain_nm_min"] = out["tool_wear_min"] * out["torque_nm"]
    return out


def feature_columns(engineered: bool) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column lists for the chosen feature set."""
    numeric = NUMERIC_RAW + (NUMERIC_ENGINEERED if engineered else [])
    return numeric, list(CATEGORICAL)


def make_X(df: pd.DataFrame, engineered: bool) -> pd.DataFrame:
    """Select model inputs only (never ids or failure-mode flags)."""
    numeric, categorical = feature_columns(engineered)
    frame = add_engineered(df) if engineered else df
    X = frame[numeric + categorical].copy()
    X["type"] = pd.Categorical(X["type"].astype(str), categories=["L", "M", "H"])
    return X
