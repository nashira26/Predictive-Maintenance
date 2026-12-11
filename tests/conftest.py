"""Shared fixtures.

Tests never need the real dataset: `make_ai4i_like` builds a small frame with the same
columns and roughly the same failure rules as AI4I 2020. It is for testing code paths
only; no reported result comes from it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ai4i_like(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = rng.choice(["L", "M", "H"], size=n, p=[0.5, 0.3, 0.2])
    air = 300 + rng.normal(0, 2, n)
    process = air + 10 + rng.normal(0, 1, n)
    rpm = np.clip(rng.normal(1540, 180, n), 1170, 2890)
    torque = np.clip(rng.normal(40, 10, n), 3.8, 76.6)
    wear = rng.integers(0, 250, n)
    power = torque * rpm * 2 * np.pi / 60

    hdf = ((process - air) < 8.6) & (rpm < 1380)
    pwf = (power < 3500) | (power > 9000)
    limit = np.select([types == "L", types == "M"], [11000, 12000], 13000)
    osf = wear * torque > limit
    twf = (wear >= 200) & (rng.random(n) < 0.5)
    rnf = rng.random(n) < 0.002
    failure = hdf | pwf | osf | twf | rnf

    return pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"{t}{50000 + i}" for i, t in enumerate(types)],
            "Type": types,
            "Air temperature [K]": air.round(1),
            "Process temperature [K]": process.round(1),
            "Rotational speed [rpm]": rpm.round(0).astype(int),
            "Torque [Nm]": torque.round(1),
            "Tool wear [min]": wear,
            "Machine failure": failure.astype(int),
            "TWF": twf.astype(int),
            "HDF": hdf.astype(int),
            "PWF": pwf.astype(int),
            "OSF": osf.astype(int),
            "RNF": rnf.astype(int),
        }
    )


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_ai4i_like()


@pytest.fixture
def csv_path(tmp_path, raw_df):
    path = tmp_path / "ai4i2020.csv"
    raw_df.to_csv(path, index=False)
    return path
