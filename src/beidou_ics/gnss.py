# -*- coding: utf-8 -*-
"""RTKLIB-compatible timing-observation loader.

RTKLIB handles RINEX/RTCM decoding and positioning.  It does not provide a
single fixed CSV schema for clock bias, C/N0 and pseudorange residuals; those
quantities are usually exported after ``rnx2rtkp`` or ``rtkrcv`` post-processing.
This module defines the thin boundary used by the detector: a CSV with one row
per epoch and four columns.

Required columns (case-insensitive, ``-``/space are normalised to ``_``)::

    time, clk_bias, cn0, pr_residual

``time`` may be numeric seconds or an ISO-like timestamp.  The loader checks
finite values and a strictly increasing time axis, then returns plain NumPy
arrays for the existing feature builder.  It does not read RINEX directly and
does not claim to detect spoofing; that decision remains with the timing
features and the classifier.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

RTKLIB_COLUMNS = ("time", "clk_bias", "cn0", "pr_residual")

_ALIASES = {
    "time": ("time", "gpst", "timestamp", "epoch"),
    "clk_bias": ("clk_bias", "clock_bias", "clk", "clock"),
    "cn0": ("cn0", "cn0_dbhz", "c_n0", "cn0_db_hz"),
    "pr_residual": (
        "pr_residual",
        "pseudorange_residual",
        "pr_res",
        "pseudorange_res",
    ),
}


def _normalise(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("/", "_")
    )


def _pick_column(columns: Iterable[str], key: str) -> str:
    normalised = {_normalise(col): col for col in columns}
    for alias in _ALIASES[key]:
        if alias in normalised:
            return normalised[alias]
    raise ValueError(
        f"missing column {key!r}; expected one of {_ALIASES[key]}, "
        f"got {list(columns)}"
    )


def _time_seconds(series) -> np.ndarray:
    import pandas as pd

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        values = numeric.to_numpy(dtype=float)
    else:
        parsed = pd.to_datetime(series, errors="coerce")
        if parsed.isna().any():
            raise ValueError("time column is neither numeric nor a valid timestamp")
        values = (parsed - parsed.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError("time column is empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("time column contains non-finite values")
    if np.any(np.diff(values) <= 0):
        raise ValueError("time column must be strictly increasing")
    return values


def load_rtklib_timing_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a four-column RTKLIB timing CSV.

    Returns ``(time_s, clk_bias, cn0, pr_residual)`` as float arrays.  The
    schema is deliberately narrow so that an export from RTKLIB, a receiver
    vendor tool, or a laboratory logger can be checked before it enters the
    detector.
    """
    import pandas as pd

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{path} contains no rows")

    time_col = _pick_column(frame.columns, "time")
    clk_col = _pick_column(frame.columns, "clk_bias")
    cn0_col = _pick_column(frame.columns, "cn0")
    pr_col = _pick_column(frame.columns, "pr_residual")

    time_s = _time_seconds(frame[time_col])
    clk = pd.to_numeric(frame[clk_col], errors="raise").to_numpy(dtype=float)
    cn0 = pd.to_numeric(frame[cn0_col], errors="raise").to_numpy(dtype=float)
    pr = pd.to_numeric(frame[pr_col], errors="raise").to_numpy(dtype=float)

    for name, values in (("clk_bias", clk), ("cn0", cn0), ("pr_residual", pr)):
        if values.shape != time_s.shape:
            raise ValueError(f"{name} has {values.size} rows, expected {time_s.size}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} contains non-finite values")

    return time_s, clk, cn0, pr


def build_rtklib_timing_features(
    path: str | Path,
    train_idx,
    base_std: tuple[float, float, float],
) -> np.ndarray:
    """Load a CSV and build the same 6-D timing feature matrix as the paper.

    ``train_idx`` indexes the normal training rows used to estimate the robust
    centre and the first-difference scale.  ``base_std`` is the synthetic noise
    scale tuple ``(clk, cn0, pr)`` used by the benchmark; for field data it
    should be estimated from the normal training segment instead.
    """
    from .detector import build_timing_feature_matrix

    _, clk, cn0, pr = load_rtklib_timing_csv(path)
    return build_timing_feature_matrix(
        clk,
        cn0,
        pr,
        np.asarray(train_idx, dtype=int),
        base_std,
    )
