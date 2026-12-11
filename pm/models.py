"""Model definitions: one preprocessing step plus a classifier, as a sklearn Pipeline."""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from pm.config import RANDOM_SEED, TYPES

MODEL_NAMES = ["logistic_regression", "xgboost", "lightgbm"]


def preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(categories=[TYPES], handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )


def build(
    name: str,
    numeric: list[str],
    categorical: list[str],
    y_train,
    fast: bool = False,
    seed: int = RANDOM_SEED,
) -> Pipeline:
    """Build an unfitted pipeline. Class imbalance is handled with class weights."""
    y_train = np.asarray(y_train)
    pos = max(int(y_train.sum()), 1)
    neg = len(y_train) - pos
    n_trees = 50 if fast else 400

    if name == "logistic_regression":
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    elif name == "xgboost":
        clf = XGBClassifier(
            n_estimators=n_trees,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=neg / pos,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=2,
        )
    elif name == "lightgbm":
        clf = LGBMClassifier(
            n_estimators=n_trees,
            num_leaves=15,
            learning_rate=0.05,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
    else:
        raise ValueError(f"unknown model: {name}")

    return Pipeline([("prep", preprocessor(numeric, categorical)), ("clf", clf)])
