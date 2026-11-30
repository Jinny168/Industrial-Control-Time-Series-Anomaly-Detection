# -*- coding: utf-8 -*-
"""Run the synthetic causal pressure test.

Usage:
    python scripts/run_causal_stress_test.py
    python scripts/run_causal_stress_test.py --seeds 42 43 44 45 46
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the strong-coupling causal stress test.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Random seeds (default: 42 43 44 45 46).",
    )
    parser.add_argument(
        "--out-dir",
        default="results/causal",
        help="Output directory (default: results/causal).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from beidou_ics import causal

    causal.main(args.out_dir, args.seeds)


if __name__ == "__main__":
    main()
