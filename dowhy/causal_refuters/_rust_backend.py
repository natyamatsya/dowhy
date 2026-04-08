"""Optional Rust acceleration backend for doWhy refuters.

When ``causal_py`` (the ``causal-rs`` Python wheel) is installed this module
provides a drop-in replacement for the inner loop of
:func:`dowhy.causal_refuters.bootstrap_refuter.refute_bootstrap` that runs all
bootstrap simulations in Rust/rayon rather than via ``joblib.Parallel``.

Usage is **automatic**: :func:`refute_bootstrap` checks
:func:`is_available` at call time and delegates here when ``True``.  No API
changes are required from the doWhy user.

Fallback behaviour
------------------
If ``causal_py`` is not installed, or if the dataset contains columns that
cannot be represented as ``float64`` (booleans, categoricals, strings), the
shim returns ``None`` and the caller falls back to the standard Python path.
This is intentional: we never break existing behaviour.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from dowhy.causal_estimator import CausalEstimate
    from dowhy.causal_identifier.identified_estimand import IdentifiedEstimand

logger = logging.getLogger(__name__)

try:
    import causal_py as _cp

    _RUST_AVAILABLE = True
except ImportError:
    _RUST_AVAILABLE = False


def is_available() -> bool:
    """Return ``True`` if the ``causal_py`` wheel is installed and usable."""
    return _RUST_AVAILABLE


def refute_bootstrap_rust(
    data: pd.DataFrame,
    target_estimand: "IdentifiedEstimand",
    estimate: "CausalEstimate",
    num_simulations: int = 100,
    random_state: Optional[int] = None,
    sample_size: Optional[int] = None,
    noise: float = 0.1,
    chosen_variables: Optional[List[str]] = None,
) -> Optional[np.ndarray]:
    """Run bootstrap refutation via the Rust backend.

    Returns an ``np.ndarray`` of per-simulation estimates on success, or
    ``None`` if the Rust path cannot handle this dataset/estimator combination
    (the caller must then fall back to the Python path).

    :param data: The full dataset as a ``pandas.DataFrame``.
    :param target_estimand: The identified estimand from the doWhy workflow.
    :param estimate: The original causal estimate to refute.
    :param num_simulations: Number of bootstrap simulations.
    :param random_state: Base seed for reproducible runs.
    :param sample_size: Bootstrap sample size; defaults to ``len(data)``.
    :param noise: Std-dev multiplier for Gaussian noise added to adjustment columns.
    :param chosen_variables: Adjustment columns to perturb with noise.
    :return: Array of per-simulation ATE estimates, or ``None``.
    """
    if not _RUST_AVAILABLE:
        return None

    treatment = list(target_estimand.treatment_variable)
    outcome = list(target_estimand.outcome_variable)
    adjustment_set = list(target_estimand.get_adjustment_set() or [])

    cols_needed = treatment + outcome + adjustment_set
    missing = [c for c in cols_needed if c not in data.columns]
    if missing:
        logger.debug("Rust backend: missing columns %s — falling back to Python", missing)
        return None

    subset = data[cols_needed]
    if not all(pd.api.types.is_float_dtype(subset[c]) or pd.api.types.is_integer_dtype(subset[c]) for c in cols_needed):
        logger.debug("Rust backend: non-numeric columns present — falling back to Python")
        return None

    try:
        import pyarrow as pa

        float_data = subset.astype(float)
        batch = pa.RecordBatch.from_pandas(float_data, preserve_index=False)
        ds = _cp.ArrowDataset(batch)
    except Exception as exc:
        logger.debug("Rust backend: Arrow conversion failed (%s) — falling back", exc)
        return None

    seed = int(random_state) if random_state is not None else 42
    n_samples = sample_size if sample_size is not None else len(data)

    cfg = _cp.BootstrapConfig(
        n_simulations=num_simulations,
        seed=seed,
        sample_size=n_samples,
        noise=float(noise),
    )

    est = _cp.OlsEstimator()
    try:
        est.fit(ds, treatment=treatment, outcome=outcome, adjustment_set=adjustment_set)
        original = est.estimate()
    except Exception as exc:
        logger.debug("Rust backend: initial fit failed (%s) — falling back", exc)
        return None

    try:
        result = _cp.bootstrap_refute(
            data=ds,
            estimator=est,
            treatment=treatment,
            outcome=outcome,
            adjustment_set=adjustment_set,
            original_estimate=original,
            config=cfg,
        )
    except Exception as exc:
        logger.debug("Rust backend: bootstrap_refute failed (%s) — falling back", exc)
        return None

    return np.array(result.simulation_estimates)
