# -*- coding: utf-8 -*-
"""Run the main synthetic experiment.

Usage:
    python scripts/run_main_experiment.py --seed 42
    python scripts/run_main_experiment.py --seed 43 --out-dir results/main/seed_43
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the dual-stream anomaly detector.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory; defaults to results/main/seed_<seed>.",
    )
    parser.add_argument(
        "--pvalue-backend",
        choices=("numpy", "nonconform"),
        default="numpy",
        help="Conformal p-value backend (default: numpy reference path).",
    )
    parser.add_argument(
        "--rule-backend",
        choices=("numpy", "rtamt"),
        default="numpy",
        help="L0-L3 rule backend (default: numpy reference path).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["SIM_SEED"] = str(args.seed)
    out_dir = args.out_dir or f"results/main/seed_{args.seed}"
    # Import after setting SIM_SEED: detector reads the seed at import time.
    from beidou_ics import detector

    detector.main(
        out_dir,
        pvalue_backend=args.pvalue_backend,
        rule_backend=args.rule_backend,
    )


if __name__ == "__main__":
    main()
