"""Train, compare and save a machine-failure classifier.

Usage:
  python -m pm.train --data data/ai4i2020.csv            # full run, logs to MLflow
  python -m pm.train --data data/ai4i2020.csv --no-mlflow
  python -m pm.train --download                           # fetch the CSV from UCI first

Steps:
  1. Load and validate the data; hold out 20% as a test set (stratified), used once.
  2. For each feature set (raw, engineered) and model (logistic regression, XGBoost,
     LightGBM), run stratified 5-fold cross-validation on the other 80%.
  3. Pick the combination with the best mean cross-validated PR-AUC, or the one
     named with --model/--features (used when the top models are tied).
  4. Choose the decision threshold on its out-of-fold predictions (max F2).
  5. Refit on the full 80%, evaluate once on the test set, save the model.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from pm import __version__
from pm.config import FAILURE_MODE_COLUMNS, NUMERIC_ENGINEERED, NUMERIC_RAW, RANDOM_SEED, TARGET
from pm.data import download, load
from pm.evaluate import always_no_failure, choose_threshold, ranking_metrics, threshold_metrics
from pm.features import add_engineered, feature_columns, make_X
from pm.models import MODEL_NAMES, build

log = logging.getLogger("pm.train")

FEATURE_SETS = {"raw": False, "engineered": True}
MODE_LABELS = {
    "twf": "Tool wear (TWF)",
    "hdf": "Heat dissipation (HDF)",
    "pwf": "Power (PWF)",
    "osf": "Overstrain (OSF)",
    "rnf": "Random (RNF)",
    "none": "No type recorded",
}


def cross_validate(name, engineered, X, y, folds, fast, seed):
    """Stratified k-fold CV. Returns per-fold metrics and out-of-fold probabilities."""
    numeric, categorical = feature_columns(engineered)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    fold_scores = []
    for tr, va in skf.split(X, y):
        model = build(name, numeric, categorical, y.iloc[tr], fast=fast, seed=seed)
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        fold_scores.append(ranking_metrics(y.iloc[va], p))
    pr = [s["pr_auc"] for s in fold_scores]
    roc = [s["roc_auc"] for s in fold_scores]
    return {
        "pr_auc_mean": float(np.mean(pr)),
        "pr_auc_std": float(np.std(pr)),
        "roc_auc_mean": float(np.mean(roc)),
        "roc_auc_std": float(np.std(roc)),
    }, oof


def training_ranges(df: pd.DataFrame) -> dict[str, list[float]]:
    eng = add_engineered(df)
    return {c: [float(eng[c].min()), float(eng[c].max())] for c in NUMERIC_RAW + NUMERIC_ENGINEERED}


def explain(model, X_test: pd.DataFrame, reports: Path) -> list[tuple[str, float]]:
    """Mean |SHAP value| per feature for the fitted model, plus a summary plot."""
    import shap

    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    Xt = pd.DataFrame(prep.transform(X_test), columns=prep.get_feature_names_out())
    if hasattr(clf, "feature_importances_"):
        explainer = shap.TreeExplainer(clf)
    else:
        explainer = shap.LinearExplainer(clf, Xt)
    values = explainer.shap_values(Xt)
    if isinstance(values, list):  # some versions return one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    importance = sorted(
        zip(Xt.columns, np.abs(values).mean(axis=0)), key=lambda t: t[1], reverse=True
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shap.summary_plot(values, Xt, show=False, max_display=12)
        plt.tight_layout()
        plt.savefig(reports / "shap_summary.png", dpi=150)
        plt.close()
    except Exception as exc:  # plotting is optional
        log.warning("SHAP plot skipped: %s", exc)
    return [(name, float(v)) for name, v in importance]


def write_results(path: Path, cv_rows, best, test, baseline, threshold, importance, meta):
    lines = [
        "# Results",
        "",
        f"Data: {meta['data_rows']:,} rows, {meta['data_failures']} failures "
        f"({meta['data_failure_rate']:.2%}). Test set: {meta['test_rows']:,} rows held out (stratified, seed {meta['seed']}).",
        "",
        f"## Cross-validation ({meta['folds']}-fold, on the 80% training split)",
        "",
        "| Model | Features | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) |",
        "| --- | --- | --- | --- |",
    ]
    for r in sorted(cv_rows, key=lambda r: -r["pr_auc_mean"]):
        mark = " **(selected)**" if (r["model"], r["features"]) == (best["model"], best["features"]) else ""
        lines.append(
            f"| {r['model']}{mark} | {r['features']} | {r['pr_auc_mean']:.3f} ± {r['pr_auc_std']:.3f} "
            f"| {r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f} |"
        )
    lines += [
        "",
        f"Selection: {best['selected_by']}.",
        "",
        f"## Test set ({best['model']}, {best['features']} features, threshold {threshold:.3f})",
        "",
        "Threshold chosen on out-of-fold training predictions to maximise F2 "
        "(recall weighted twice as much as precision), then applied once to the test set.",
        "",
        "| Metric | Model | Always 'no failure' |",
        "| --- | --- | --- |",
        f"| PR-AUC | {test['pr_auc']:.3f} | {baseline['pr_auc']:.3f} |",
        f"| ROC-AUC | {test['roc_auc']:.3f} | 0.500 |",
        f"| Recall (failures caught) | {test['recall']:.3f} | 0.000 |",
        f"| Precision (alerts that were real) | {test['precision']:.3f} | n/a |",
        f"| F2 | {test['f2']:.3f} | 0.000 |",
        f"| Accuracy | {test['accuracy']:.3f} | {baseline['accuracy']:.3f} |",
        "",
        f"Confusion matrix: {test['tp']} failures caught, {test['fn']} missed, "
        f"{test['fp']} false alarms, {test['tn']} correct 'no failure'.",
        "",
        "## Test recall by failure type",
        "",
        "The failure-type flags are never model inputs; they are used here only to see which failures are caught. A failure can have more than one type.",
        "",
        "| Failure type | Failures in test set | Caught |",
        "| --- | --- | --- |",
        *[
            f"| {MODE_LABELS.get(k, k)} | {v['failures']} | {v['caught']} |"
            for k, v in test.get("by_failure_type", {}).items()
        ],
        "",
        "## Most important features (mean |SHAP| on the test set)",
        "",
        "| Feature | Mean abs SHAP |",
        "| --- | --- |",
    ]
    lines += [f"| {n} | {v:.3f} |" for n, v in importance[:10]]
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Train the machine-failure model.")
    ap.add_argument("--data", default="data/ai4i2020.csv")
    ap.add_argument("--download", action="store_true", help="download the CSV from UCI if missing")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--fast", action="store_true", help="small models (for tests)")
    ap.add_argument("--model", choices=MODEL_NAMES, help="use this model instead of the best by CV")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="engineered",
                    help="feature set for --model (default: engineered)")
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    data_path = download(Path(args.data).parent) if args.download else Path(args.data)
    df, report = load(data_path)
    for note in report.notes:
        log.info(note)

    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df[TARGET], random_state=args.seed
    )
    y_train = train_df[TARGET].reset_index(drop=True)
    y_test = test_df[TARGET].reset_index(drop=True)

    mlflow = None
    if not args.no_mlflow:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow as _mlflow

        mlflow = _mlflow
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment("predictive-maintenance")

    cv_rows, oof_by_key = [], {}
    for fname, engineered in FEATURE_SETS.items():
        X_train = make_X(train_df, engineered).reset_index(drop=True)
        for mname in MODEL_NAMES:
            scores, oof = cross_validate(mname, engineered, X_train, y_train, args.folds, args.fast, args.seed)
            row = {"model": mname, "features": fname, **scores}
            cv_rows.append(row)
            oof_by_key[(mname, fname)] = oof
            log.info("%s / %s: PR-AUC %.3f ± %.3f", mname, fname, scores["pr_auc_mean"], scores["pr_auc_std"])
            if mlflow:
                with mlflow.start_run(run_name=f"cv-{mname}-{fname}"):
                    mlflow.log_params({"model": mname, "features": fname, "folds": args.folds, "seed": args.seed, "fast": args.fast})
                    mlflow.log_metrics({f"cv_{k}": v for k, v in scores.items()})

    top = max(cv_rows, key=lambda r: r["pr_auc_mean"])
    if args.model:
        # Fixed choice, e.g. when the top models are tied within cross-validation noise.
        best = next(r for r in cv_rows if (r["model"], r["features"]) == (args.model, args.features))
        best["selected_by"] = "fixed with --model/--features"
        log.info(
            "using %s / %s as requested (best by CV: %s / %s, PR-AUC %.3f vs %.3f)",
            best["model"], best["features"], top["model"], top["features"],
            best["pr_auc_mean"], top["pr_auc_mean"],
        )
    else:
        best = top
        best["selected_by"] = "best mean CV PR-AUC"
    engineered = FEATURE_SETS[best["features"]]
    threshold = choose_threshold(y_train, oof_by_key[(best["model"], best["features"])])

    numeric, categorical = feature_columns(engineered)
    X_train = make_X(train_df, engineered)
    X_test = make_X(test_df, engineered)
    model = build(best["model"], numeric, categorical, y_train, fast=args.fast, seed=args.seed)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    test = {
        **ranking_metrics(y_test, proba),
        **threshold_metrics(y_test, proba, threshold),
        "accuracy": float(((proba >= threshold).astype(int) == y_test.to_numpy()).mean()),
    }
    baseline = always_no_failure(y_test)

    # Which kinds of failure does the model catch? The failure-mode flags are never model
    # inputs; they are used here only to break the test-set recall down by failure type.
    caught = proba >= threshold
    by_mode = {}
    for col in FAILURE_MODE_COLUMNS:
        mask = (test_df[col].to_numpy() == 1) & (y_test.to_numpy() == 1)
        if mask.sum():
            by_mode[col] = {"failures": int(mask.sum()), "caught": int(caught[mask].sum())}
    no_mode = (y_test.to_numpy() == 1) & (test_df[FAILURE_MODE_COLUMNS].sum(axis=1).to_numpy() == 0)
    if no_mode.sum():
        by_mode["none"] = {"failures": int(no_mode.sum()), "caught": int(caught[no_mode].sum())}
    test["by_failure_type"] = by_mode

    importance = []
    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    if not args.no_shap:
        importance = explain(model, X_test, reports)

    now = datetime.now(timezone.utc)
    version = f"{now:%Y%m%d}-{best['model']}-{best['features']}"
    meta = {
        "model_version": version,
        "model": best["model"],
        "features": best["features"],
        "numeric_features": numeric,
        "categorical_features": categorical,
        "threshold": threshold,
        "threshold_rule": "max F2 on out-of-fold training predictions",
        "training_ranges": training_ranges(train_df),
        "cv": cv_rows,
        "test_metrics": test,
        "baseline_always_no_failure": baseline,
        "data_rows": report.rows,
        "data_failures": report.failures,
        "data_failure_rate": report.failure_rate,
        "test_rows": len(test_df),
        "seed": args.seed,
        "folds": args.folds,
        "fast": args.fast,
        "trained_at": now.isoformat(),
        "package_version": __version__,
        "python": platform.python_version(),
    }
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "model.joblib")
    (models_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_results(reports / "results.md", cv_rows, best, test, baseline, threshold, importance, meta)
    log.info("saved %s (test PR-AUC %.3f, recall %.3f, precision %.3f)", version, test["pr_auc"], test["recall"], test["precision"])

    if mlflow:
        with mlflow.start_run(run_name=f"final-{best['model']}-{best['features']}"):
            mlflow.log_params({"model": best["model"], "features": best["features"], "threshold": threshold, "seed": args.seed})
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(models_dir / "model.joblib"))
            mlflow.log_artifact(str(models_dir / "metadata.json"))
            mlflow.log_artifact(str(reports / "results.md"))
            if (reports / "shap_summary.png").exists():
                mlflow.log_artifact(str(reports / "shap_summary.png"))
    return meta


if __name__ == "__main__":
    main()
