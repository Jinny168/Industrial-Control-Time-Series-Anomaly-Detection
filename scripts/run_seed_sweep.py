# -*- coding: utf-8 -*-
"""Run the main experiment for several seeds.

Usage:
    python scripts/run_seed_sweep.py
    python scripts/run_seed_sweep.py --seeds 42 43 44 45 46
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_MAIN = ROOT / "scripts" / "run_main_experiment.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the main experiment across seeds.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Random seeds (default: 42 43 44 45 46).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for seed in args.seeds:
        out_dir = ROOT / "results" / "main" / f"seed_{seed}"
        cmd = [
            sys.executable,
            str(RUN_MAIN),
            "--seed",
            str(seed),
            "--out-dir",
            str(out_dir),
        ]
        print("running:", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
