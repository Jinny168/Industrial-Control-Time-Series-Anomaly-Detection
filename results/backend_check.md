# Optional backend cross-check

- Seeds: 42, 43, 44, 45, 46
- Reference: p-values `numpy`, rules `numpy`
- Optional: p-values `nonconform`, rules `rtamt`
- Metric match: **yes**
- RTKLIB CSV: 12 rows -> feature shape `[12, 6]`

| Seed | Match | Differences | AUC | F1 | FAR | Mean delay | Coverage |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | yes | 0 | 0.8635 | 0.7624 | 0.0666 | 4.38 | 0.8895 |
| 43 | yes | 0 | 0.9088 | 0.8159 | 0.0523 | 7.0 | 0.9093 |
| 44 | yes | 0 | 0.8861 | 0.7846 | 0.055 | 17.5 | 0.9116 |
| 45 | yes | 0 | 0.8993 | 0.7907 | 0.0582 | 9.0 | 0.9118 |
| 46 | yes | 0 | 0.8332 | 0.7428 | 0.0657 | 9.12 | 0.9007 |

The optional path uses the same synthetic data, PCA residual, IsolationForest scores, calibration and rule formulas. It is an implementation cross-check, not a new experiment.
