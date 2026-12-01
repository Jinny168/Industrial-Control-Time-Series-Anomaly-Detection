# BeiDou-ICS Anomaly Detection

Code and synthetic results for the manuscript:

> **融合北斗时间戳与保形置信度的工控时序异常检测方法**  
> *An Industrial Control Time-Series Anomaly Detection Method Fusing BeiDou Timestamps with Conformal-Calibrated Confidence*

The repository contains a reproducible synthetic benchmark, the dual-stream detector, the conformal calibration and rule layer, and the strong-coupling causal stress test. It contains **no field data** and no site coordinates, process parameters, or confidential information.

## What is here

- `src/beidou_ics/detector.py` — synthetic data generation, PCA reconstruction residual, BeiDou timing features, IsolationForest, split conformal calibration, KDE threshold, L0–L3 rule layer, and metrics.
- `src/beidou_ics/backends.py` — thin adapters for `nonconform` (conformal p-values) and `RTAMT` (STL rule layer).
- `src/beidou_ics/gnss.py` — four-column RTKLIB timing-observation CSV loader.
- `src/beidou_ics/causal.py` — strong cross-coupled factor model with a 2×2 timing/behavior intervention.
- `scripts/run_main_experiment.py` — run the main experiment for one seed.
- `scripts/run_causal_stress_test.py` — run the causal stress test for the five seeds.
- `scripts/run_seed_sweep.py` — run the main experiment for seeds 42–46.
- `scripts/verify_backends.py` — run the reference and optional-backend paths, compare every metric, and check the RTKLIB CSV contract.
- `tests/test_backends.py` — unit tests for the adapters and the CSV schema.
- `results/main/seed_42` … `results/main/seed_46` — archived outputs.
- `results/causal` — archived causal stress-test output.
- `results/backend_check.json` / `.md` — five-seed comparison of the reference and optional-backend paths.
- `examples/rtklib_timing_sample.csv` — schema example only; synthetic values, not field data.

## Open-source component mapping

The paper describes a thin interface layer rather than a new estimator. The mapping is:

| Function | Project | License | Role in this repository |
|---|---|---|---|
| PCA / IsolationForest | [scikit-learn](https://github.com/scikit-learn/scikit-learn) | BSD-3-Clause | Default path; `PCA`, `IsolationForest`, metrics. |
| Conformal p-values | [nonconform](https://github.com/OliverHennhoefer/nonconform) | BSD-3-Clause | Optional `--pvalue-backend nonconform`; calibrates the existing score vector. |
| STL rule layer | [RTAMT](https://github.com/nickovic/rtamt) | BSD-3-Clause | Optional `--rule-backend rtamt`; evaluates R1/R2 as discrete-time STL. |
| BeiDou raw quantities | [RTKLIB](https://github.com/tomojitakasu/RTKLIB) | BSD-2-Clause plus additional clauses | External parser/positioning tool; this repo reads its exported timing CSV through `gnss.py`. |

`RTKLIB` is not a Python anomaly detector and does not decide whether a timestamp is spoofed. It handles RINEX/RTCM decoding and positioning; the four exported quantities (`time`, `clk_bias`, `cn0`, `pr_residual`) enter the same 6-D timing feature builder used by the benchmark. The loader validates the schema; it does not parse RINEX directly.

The manuscript's Section 2.4 sentence maps to this repository as follows: `scikit-learn` is the default PCA/IsolationForest path; `nonconform` is the optional p-value path; `RTAMT` is the optional STL rule path; `RTKLIB` is the external raw-observation/positioning tool behind the CSV boundary. The code keeps the interface layer thin and does not claim that these packages provide field spoofing detection.

`nonconform` and `RTAMT` are optional because they add environment constraints: `nonconform` needs Python ≥ 3.11, while `RTAMT` 0.4.10 supports Python < 3.13. The core reference path stays on `requirements.txt` and works on Python 3.11–3.13.

## Quick start

```bash
git clone https://github.com/Jinny168/Industrial-Control-Time-Series-Anomaly-Detection.git
cd Industrial-Control-Time-Series-Anomaly-Detection

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/run_main_experiment.py --seed 42
python scripts/run_causal_stress_test.py
```

The commands are shell-neutral: they do not depend on PowerShell environment variables or a fixed working directory. The main run writes `results/main/seed_42/metrics.json` and `metrics.md`; the causal run writes `results/causal/metrics.json`.

To reproduce the five-seed table:

```bash
python scripts/run_seed_sweep.py
```

### Optional backends

Use Python 3.11 or 3.12 for this environment:

```bash
python -m venv .venv-backends
# Windows: .venv-backends\Scripts\activate
# macOS/Linux: source .venv-backends/bin/activate
python -m pip install -r requirements-backends.txt

# Run the same experiment through nonconform and RTAMT
python scripts/run_main_experiment.py --seed 42 \
    --pvalue-backend nonconform --rule-backend rtamt

# Compare every reported metric with the NumPy reference path
python scripts/verify_backends.py --seeds 42 43 44 45 46
```

`verify_backends.py` writes `results/backend_check.json` and `.md`. The optional path uses the same synthetic data, PCA residual, IsolationForest scores, calibration set and rule formulas. It is an implementation cross-check, not a new experiment; the expected metric difference is zero. The archived run over all five seeds found no differences.

Run the unit tests with:

```bash
python -m unittest discover -s tests -v
```

## Expected result snapshot

The archived `results/main` outputs were produced by the NumPy reference path. The optional-backend run matches them point for point on all five seeds; see `results/backend_check.md`.

Main experiment, seed 42, 45% anomalous test set (8,000 points: 4,400 normal + 3,600 anomalous):

| Metric | Value |
|---|---:|
| AUC | 0.8635 |
| Precision / F1 (45%) | 0.8911 / 0.7624 |
| Precision / F1 (18% reweighted) | 0.687 / 0.676 |
| Recall | 0.6661 |
| FAR | 0.0666 |
| Mean delay | 4.38 samples |
| Window-level detection | 8/8 |
| Conformal coverage | 0.8895 (target 0.900) |

Five seeds (sample standard deviation, n−1): AUC 0.878±0.030, F1 0.779±0.028, FAR 0.060±0.006, coverage 0.905±0.010, timing-feature-removed AUC 0.619±0.030.

Causal stress test (5 seeds × 4 blocks), behavior-stream alarm rate:

| Condition | Alarm rate / % |
|---|---:|
| N | 10.0±1.0 |
| T | 69.8±2.4 |
| B weak | 32.9±2.2 |
| T + B weak | 71.5±2.0 |
| B strong | 91.1±0.7 |
| T + B strong | 89.9±1.0 |

## Scope and limitations

- All data are generated by explicit script parameters. The benchmark is synthetic, not a field trial.
- The main benchmark injects timing and behavior anomalies independently in the same window; it does **not** establish a causal path from timing errors to control-process observations.
- The `causal.py` experiment is a **strong-coupling synthetic pressure test**. It shows that, under a fixed cross-channel factor structure, a timing-induced reindex can create false behavior alarms and swamp weak behavior anomalies. It is not a field attack-propagation model and does not establish universal causality.
- The L3 “manual confirmation / authorized bypass” policy belongs to the manuscript’s operational discussion. The code outputs L0–L3 levels; it does not implement plant-level blocking or bypass control.
- The RTKLIB CSV loader is an interface check. It does not include a RINEX decoder, a receiver driver, or a field calibration procedure.

## Environment

Python 3.11+ with the exact versions in `requirements.txt`. The reported runs used numpy 2.3.5, pandas 2.3.3, scipy 1.16.3, and scikit-learn 1.7.2. No GPU, database, or network access is required. The optional backend environment additionally uses nonconform 2.1.0 and RTAMT 0.4.10 on Python 3.11–3.12.

## Citation

If you use this code, please cite the manuscript when the publication details are available. Until then, cite the repository URL and the manuscript title.
