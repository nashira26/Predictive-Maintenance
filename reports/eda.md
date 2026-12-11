# Data exploration (AI4I 2020)

- Rows: 10,000
- Machine failures: 339 (3.39%)
- Always predicting 'no failure' would be 96.61% accurate and catch none of them, so accuracy is not used to judge models.
- machine_failure does not always match the failure-mode flags (9 failures with no mode, 18 modes with no failure). machine_failure is used as the label as published.

## Failure types

| Failure type | Rows | Of which labelled machine_failure |
| --- | --- | --- |
| Tool wear failure (TWF) | 46 | 46 |
| Heat dissipation failure (HDF) | 115 | 115 |
| Power failure (PWF) | 95 | 95 |
| Overstrain failure (OSF) | 98 | 98 |
| Random failure (RNF) | 19 | 1 |

## Failure rate by product type

| Type | Rows | Failures | Rate |
| --- | --- | --- | --- |
| H | 1,003 | 21 | 2.09% |
| L | 6,000 | 235 | 3.92% |
| M | 2,997 | 83 | 2.77% |

## Feature ranges

| Feature | Min | Median | Max | Median (failures) | Median (no failure) |
| --- | --- | --- | --- | --- | --- |
| air_temp_k | 295.3 | 300.1 | 304.5 | 301.6 | 300.0 |
| process_temp_k | 305.7 | 310.1 | 313.8 | 310.4 | 310.0 |
| rotational_speed_rpm | 1168.0 | 1503.0 | 2886.0 | 1365.0 | 1507.0 |
| torque_nm | 3.8 | 40.1 | 76.6 | 53.7 | 39.9 |
| tool_wear_min | 0.0 | 108.0 | 253.0 | 165.0 | 107.0 |
| temp_diff_k | 7.6 | 9.8 | 12.1 | 9.3 | 9.8 |
| power_w | 1148.4 | 6271.0 | 10469.9 | 7611.4 | 6243.0 |
| strain_nm_min | 0.0 | 4012.9 | 16497.0 | 7681.8 | 3952.8 |
