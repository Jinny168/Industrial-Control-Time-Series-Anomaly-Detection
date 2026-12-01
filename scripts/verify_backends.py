# -*- coding: utf-8 -*-
"""Cross-check the optional backends against the reference path.

For each seed the script runs the same CLI twice:

* reference: ``--pvalue-backend numpy --rule-backend numpy``
* optional:  ``--pvalue-backend nonconform --rule-backend rtamt``

It then compares every reported metric.  The optional packages are only
adapters around the same scores and flags, so the expected difference is zero.
A small RTKLIB-CSV contract check is included as well.

Usage:
    python scripts/verify_backends.py --seeds 42 43
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

IGNORED_KEYS = {"runtime_sec", "backend"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare optional backends with the NumPy reference.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Seeds to check (default: 42).")
    parser.add_argument(
        "--out",
        default=str(ROOT / "results" / "backend_check.json"),
        help="Summary JSON path (default: results/backend_check.json).",
    )
    return parser.parse_args()


def run_once(seed: int, out_dir: Path, pvalue_backend: str, rule_backend: str) -> dict:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_main_experiment.py"),
        "--seed",
        str(seed),
        "--out-dir",
        str(out_dir),
        "--pvalue-backend",
        pvalue_backend,
        "--rule-backend",
        rule_backend,
    ]
    try:
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            sys.stderr.write(exc.stdout)
        if exc.stderr:
            sys.stderr.write(exc.stderr)
        raise
    with open(out_dir / "metrics.json", encoding="utf-8") as handle:
        return json.load(handle)


def diff_values(reference, optional, path: str = "") -> list[dict]:
    """Return the first differences between two result trees."""
    differences: list[dict] = []
    if isinstance(reference, dict) and isinstance(optional, dict):
        keys = sorted(set(reference) | set(optional))
        for key in keys:
            if key in IGNORED_KEYS:
                continue
            child = f"{path}.{key}" if path else key
            if key not in reference or key not in optional:
                differences.append(
                    {
                        "path": child,
                        "reference": reference.get(key),
                        "optional": optional.get(key),
                    }
                )
            else:
                differences.extend(diff_values(reference[key], optional[key], child))
    elif isinstance(reference, list) and isinstance(optional, list):
        if len(reference) != len(optional):
            differences.append({"path": path, "reference": len(reference), "optional": len(optional)})
        else:
            for index, (left, right) in enumerate(zip(reference, optional)):
                differences.extend(diff_values(left, right, f"{path}[{index}]"))
    elif isinstance(reference, float) and isinstance(optional, float):
        if not math.isclose(reference, optional, rel_tol=0.0, abs_tol=1e-12):
            differences.append({"path": path, "reference": reference, "optional": optional})
    elif reference != optional:
        differences.append({"path": path, "reference": reference, "optional": optional})
    return differences


def check_rtklib_csv() -> dict:
    from beidou_ics import gnss

    sample = ROOT / "examples" / "rtklib_timing_sample.csv"
    time_s, clk, cn0, pr = gnss.load_rtklib_timing_csv(sample)
    features = gnss.build_rtklib_timing_features(
        sample,
        train_idx=range(8),
        base_std=(0.20, 0.50, 0.30),
    )
    if features.shape != (time_s.size, 6):
        raise AssertionError(f"unexpected feature shape: {features.shape}")
    if not np.isfinite(features).all():
        raise AssertionError("feature matrix contains NaN or Inf")
    return {
        "csv": sample.relative_to(ROOT).as_posix(),
        "rows": int(time_s.size),
        "feature_shape": list(features.shape),
        "finite": bool(np.isfinite(features).all()),
    }


def main() -> int:
    args = parse_args()
    summary = {
        "seeds": args.seeds,
        "reference": {"pvalues": "numpy", "rules": "numpy"},
        "optional": {"pvalues": "nonconform", "rules": "rtamt"},
        "per_seed": [],
        "match": True,
        "rtklib_csv": None,
    }

    with tempfile.TemporaryDirectory(prefix="beidou_backend_check_") as tmp:
        tmp_root = Path(tmp)
        for seed in args.seeds:
            reference = run_once(seed, tmp_root / f"ref_{seed}", "numpy", "numpy")
            optional = run_once(seed, tmp_root / f"opt_{seed}", "nonconform", "rtamt")
            differences = diff_values(reference, optional)
            summary["per_seed"].append(
                {
                    "seed": seed,
                    "match": not differences,
                    "n_differences": len(differences),
                    "differences": differences[:10],
                    "main": {
                        "auc": optional["main"]["auc"],
                        "f1": optional["main"]["f1"],
                        "far": optional["main"]["far"],
                        "mean_delay_samples": optional["main"]["mean_delay_samples"],
                    },
                    "coverage": optional["conformal"]["empirical_coverage"],
                }
            )
            if differences:
                summary["match"] = False

    summary["rtklib_csv"] = check_rtklib_csv()
    summary["match"] = bool(summary["match"] and summary["rtklib_csv"]["finite"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    md_path = out_path.with_suffix(".md")
    lines = [
        "# Optional backend cross-check",
        "",
        f"- Seeds: {', '.join(str(s) for s in args.seeds)}",
        f"- Reference: p-values `{summary['reference']['pvalues']}`, rules `{summary['reference']['rules']}`",
        f"- Optional: p-values `{summary['optional']['pvalues']}`, rules `{summary['optional']['rules']}`",
        f"- Metric match: **{'yes' if summary['match'] else 'no'}**",
        f"- RTKLIB CSV: {summary['rtklib_csv']['rows']} rows -> feature shape "
        f"`{summary['rtklib_csv']['feature_shape']}`",
        "",
        "| Seed | Match | Differences | AUC | F1 | FAR | Mean delay | Coverage |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["per_seed"]:
        main = row["main"]
        lines.append(
            f"| {row['seed']} | {'yes' if row['match'] else 'no'} | {row['n_differences']} | "
            f"{main['auc']} | {main['f1']} | {main['far']} | {main['mean_delay_samples']} | "
            f"{row['coverage']} |"
        )
    lines.extend(
        [
            "",
            "The optional path uses the same synthetic data, PCA residual, IsolationForest scores, "
            "calibration and rule formulas. It is an implementation cross-check, not a new experiment.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {out_path}")
    return 0 if summary["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
