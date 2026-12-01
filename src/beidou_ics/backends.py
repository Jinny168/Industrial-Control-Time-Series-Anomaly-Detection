# -*- coding: utf-8 -*-
"""Thin adapters for the optional open-source backends.

The reference path in :mod:`beidou_ics.detector` uses only NumPy, SciPy and
scikit-learn.  The adapters here take the *same* scores and flags and hand them
to ``nonconform`` or ``RTAMT``.  They do not generate data, fit a different
model, or change the experiment definition.

Optional imports are kept inside the functions so that a core run does not
need either package installed.
"""
from __future__ import annotations

import numpy as np

BACKEND_REQUIREMENTS = "requirements-backends.txt"


class BackendUnavailable(RuntimeError):
    """Raised when an optional backend is requested but not installed."""


def _unavailable(package: str, exc: ImportError) -> BackendUnavailable:
    return BackendUnavailable(
        f"{package} is not installed. Use Python 3.11-3.12 and run "
        f"`python -m pip install -r {BACKEND_REQUIREMENTS}`. "
        f"Original import error: {exc}"
    )


class _ScoreDetector:
    """Expose precomputed anomaly scores through nonconform's detector API.

    ``nonconform`` normally wraps an estimator and calls ``decision_function``
    or ``score_samples``.  This tiny adapter lets it calibrate an existing
    score vector without refitting PCA or IsolationForest.
    """

    def fit(self, X, y=None):  # noqa: N803 - sklearn-style argument name
        self.fitted_ = True
        return self

    def decision_function(self, X):  # noqa: N803
        return np.asarray(X, dtype=float).ravel()

    def score_samples(self, X):  # noqa: N803
        return self.decision_function(X)


def nonconform_pvalues(
    cal_scores,
    test_scores,
    *,
    alpha: float = 0.10,
    seed: int = 42,
) -> np.ndarray:
    """Compute split-conformal p-values with ``nonconform``.

    The input scores are already produced by the detector, so this function
    only performs calibration and p-value calculation.  With the current data
    the result is numerically identical to
    :func:`beidou_ics.detector.conformal_pvalues`; the equivalence is checked by
    ``scripts/verify_backends.py`` and ``tests/test_backends.py``.
    """
    try:
        from nonconform import ConformalDetector, Split
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise _unavailable("nonconform", exc) from exc

    cal = np.asarray(cal_scores, dtype=float).ravel()
    test = np.asarray(test_scores, dtype=float).ravel()
    if cal.size == 0:
        raise ValueError("cal_scores must contain at least one value")
    if not np.all(np.isfinite(cal)) or not np.all(np.isfinite(test)):
        raise ValueError("scores must be finite")

    # The base detector is already fitted.  ``Split`` is required by
    # nonconform's detached calibrate() path; no rows are held out here.
    base = _ScoreDetector().fit(cal.reshape(-1, 1))
    detector = ConformalDetector(
        detector=base,
        strategy=Split(n_calib=int(cal.size)),
        score_polarity="higher_is_anomalous",
        seed=seed,
        alpha=alpha,
    )
    detector.calibrate(cal.reshape(-1, 1))
    pvalues = detector.compute_p_values(test.reshape(-1, 1))
    return np.asarray(pvalues, dtype=float).ravel()


def _rtamt_eval(spec, dataset: dict) -> np.ndarray:
    rows = spec.evaluate(dataset)
    return np.asarray([row[1] for row in rows], dtype=float)


def rtamt_rule_layer(
    fused_flag,
    beh_flag,
    tim_flag,
    k: int = 3,
    w: int = 10,
):
    """Evaluate the L0-L3 rule layer as discrete-time STL with RTAMT.

    The two formulas mirror the NumPy implementation exactly:

    * R1: ``historically[0:k-1](fused)`` - ``k`` consecutive fused alarms.
    * R2: ``fused and not historically[0:w-1](beh < 0.5) and
      not historically[0:w-1](tim < 0.5)`` - a fused alarm with at least one
      behavior alarm and one timing alarm in the last ``w`` samples.

    ``not historically[0:w-1](x < 0.5)`` is used because RTAMT's past-time
    ``historically`` is the dual of "at least once in the window".  The first
    ``k-1`` and ``w-1`` samples are forced off because the reference
    implementation needs a full window there; RTAMT otherwise evaluates a
    bounded formula over the available prefix.
    """
    try:
        from rtamt import StlDiscreteTimeOfflineSpecification
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise _unavailable("rtamt", exc) from exc

    fused = np.asarray(fused_flag, dtype=bool).ravel()
    beh = np.asarray(beh_flag, dtype=bool).ravel()
    tim = np.asarray(tim_flag, dtype=bool).ravel()
    if not (fused.size == beh.size == tim.size):
        raise ValueError("fused_flag, beh_flag and tim_flag must have equal length")
    if k < 1 or w < 1:
        raise ValueError("k and w must be >= 1")

    n = fused.size
    stats = dict(n_l1=0, n_l2=0, n_l3=0, n_cooc=0)
    if n == 0:
        return np.zeros(0, dtype=int), stats

    time = np.arange(n, dtype=float)
    spec_cons = StlDiscreteTimeOfflineSpecification()
    spec_cons.declare_var("fused", "float")
    spec_cons.spec = f"historically[0:{k - 1}](fused > 0.5)"
    spec_cons.set_sampling_period(1, "s")
    spec_cons.parse()
    cons = _rtamt_eval(
        spec_cons,
        {"time": time, "fused": fused.astype(float)},
    ) > 0.0
    # RTAMT evaluates a bounded past-time formula over the available prefix;
    # the reference implementation needs a full k-sample window.
    cons[: min(k - 1, n)] = False

    spec_cooc = StlDiscreteTimeOfflineSpecification()
    for name in ("fused", "beh", "tim"):
        spec_cooc.declare_var(name, "float")
    spec_cooc.spec = (
        f"fused > 0.5 and not historically[0:{w - 1}](beh < 0.5) "
        f"and not historically[0:{w - 1}](tim < 0.5)"
    )
    spec_cooc.set_sampling_period(1, "s")
    spec_cooc.parse()
    cooc = _rtamt_eval(
        spec_cooc,
        {
            "time": time,
            "fused": fused.astype(float),
            "beh": beh.astype(float),
            "tim": tim.astype(float),
        },
    ) > 0.0
    cooc[: min(w - 1, n)] = False

    level = np.zeros(n, dtype=int)
    level[fused] = 1
    level[cons] = 2
    level[cooc] = 3
    stats = dict(
        n_l1=int((level == 1).sum()),
        n_l2=int((level == 2).sum()),
        n_l3=int((level == 3).sum()),
        n_cooc=int(cooc.sum()),
    )
    return level, stats
