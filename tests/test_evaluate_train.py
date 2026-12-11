import json

import numpy as np

from pm import train
from pm.evaluate import always_no_failure, choose_threshold, threshold_metrics


def test_threshold_favours_recall():
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.6, 0.7, 0.4, 0.9])
    thr = choose_threshold(y, p)
    m = threshold_metrics(y, p, thr)
    assert m["recall"] == 1.0  # catching both failures beats a cleaner but incomplete cut


def test_threshold_metrics_counts():
    m = threshold_metrics([0, 1, 1, 0], [0.9, 0.8, 0.1, 0.2], 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)


def test_baseline_is_accurate_but_useless():
    b = always_no_failure([0] * 97 + [1] * 3)
    assert b["accuracy"] == 0.97 and b["recall"] == 0.0
    assert b["pr_auc"] == 0.03


def test_train_end_to_end_on_fixture(csv_path, tmp_path):
    meta = train.main(
        [
            "--data", str(csv_path),
            "--models-dir", str(tmp_path / "models"),
            "--reports-dir", str(tmp_path / "reports"),
            "--folds", "3",
            "--fast",
            "--no-mlflow",
            "--no-shap",
        ]
    )
    assert (tmp_path / "models" / "model.joblib").exists()
    saved = json.loads((tmp_path / "models" / "metadata.json").read_text())
    assert saved["model_version"] == meta["model_version"]
    assert 0 < saved["threshold"] < 1
    assert len(saved["cv"]) == 6  # 3 models x 2 feature sets
    assert "machine_failure" not in saved["numeric_features"]
    assert (tmp_path / "reports" / "results.md").exists()


def test_train_with_fixed_model(csv_path, tmp_path):
    meta = train.main(
        [
            "--data", str(csv_path),
            "--models-dir", str(tmp_path / "models"),
            "--reports-dir", str(tmp_path / "reports"),
            "--folds", "3",
            "--fast",
            "--no-mlflow",
            "--no-shap",
            "--model", "logistic_regression",
            "--features", "raw",
        ]
    )
    assert meta["model_version"].endswith("logistic_regression-raw")
    assert "fixed with --model" in (tmp_path / "reports" / "results.md").read_text()
