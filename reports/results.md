# Results

Data: 10,000 rows, 339 failures (3.39%). Test set: 2,000 rows held out (stratified, seed 42).

## Cross-validation (5-fold, on the 80% training split)

| Model | Features | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) |
| --- | --- | --- | --- |
| xgboost | engineered | 0.865 ± 0.032 | 0.978 ± 0.011 |
| lightgbm **(selected)** | engineered | 0.862 ± 0.028 | 0.977 ± 0.011 |
| lightgbm | raw | 0.769 ± 0.039 | 0.970 ± 0.012 |
| xgboost | raw | 0.750 ± 0.036 | 0.971 ± 0.011 |
| logistic_regression | engineered | 0.459 ± 0.042 | 0.923 ± 0.013 |
| logistic_regression | raw | 0.441 ± 0.030 | 0.897 ± 0.016 |

Selection: fixed with --model/--features.

## Test set (lightgbm, engineered features, threshold 0.617)

Threshold chosen on out-of-fold training predictions to maximise F2 (recall weighted twice as much as precision), then applied once to the test set.

| Metric | Model | Always 'no failure' |
| --- | --- | --- |
| PR-AUC | 0.904 | 0.034 |
| ROC-AUC | 0.985 | 0.500 |
| Recall (failures caught) | 0.838 | 0.000 |
| Precision (alerts that were real) | 0.919 | n/a |
| F2 | 0.853 | 0.000 |
| Accuracy | 0.992 | 0.966 |

Confusion matrix: 57 failures caught, 11 missed, 5 false alarms, 1927 correct 'no failure'.

## Test recall by failure type

The failure-type flags are never model inputs; they are used here only to see which failures are caught. A failure can have more than one type.

| Failure type | Failures in test set | Caught |
| --- | --- | --- |
| Tool wear (TWF) | 10 | 2 |
| Heat dissipation (HDF) | 29 | 29 |
| Power (PWF) | 13 | 12 |
| Overstrain (OSF) | 16 | 16 |
| No type recorded | 2 | 0 |

## Most important features (mean |SHAP| on the test set)

| Feature | Mean abs SHAP |
| --- | --- |
| tool_wear_min | 0.765 |
| rotational_speed_rpm | 0.722 |
| torque_nm | 0.595 |
| temp_diff_k | 0.520 |
| process_temp_k | 0.476 |
| power_w | 0.468 |
| strain_nm_min | 0.306 |
| air_temp_k | 0.289 |
| type_M | 0.125 |
| type_H | 0.046 |
