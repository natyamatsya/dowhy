"""Tests for the causal_py (Rust) backend shim in bootstrap_refuter.

These tests cover:
  1. The shim's fallback behaviour when causal_py is NOT installed.
  2. The shim's happy path when causal_py IS installed (skipped otherwise).
  3. That refute_bootstrap produces identical structural output (CausalRefutation
     shape, refutation_type) regardless of which backend ran.

Run with:
    pytest tests/causal_refuters/test_rust_backend.py -v
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from dowhy.causal_refuters import _rust_backend
from dowhy.causal_refuters.bootstrap_refuter import refute_bootstrap


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_estimand(treatment=("T",), outcome=("Y",), adjustment=("Z",)):
    """Minimal IdentifiedEstimand-like mock."""
    m = MagicMock()
    m.treatment_variable = list(treatment)
    m.outcome_variable = list(outcome)
    m.get_adjustment_set.return_value = list(adjustment)
    m.instrumental_variables = []
    return m


def _make_estimate(value: float = 2.0):
    """Minimal CausalEstimate-like mock."""
    m = MagicMock()
    m.value = value
    m.estimator._effect_modifier_names = []
    m.estimator.get_new_estimator_object.return_value = m.estimator
    m.estimator._fit_params = {}
    m.control_value = 0
    m.treatment_value = 1
    m.estimator._target_units = "ate"
    return m


def _make_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    t = z + rng.standard_normal(n) * 0.1
    y = 2.0 * t + rng.standard_normal(n) * 0.3
    return pd.DataFrame({"Z": z, "T": t, "Y": y})


# ---------------------------------------------------------------------------
# _rust_backend unit tests (shim isolation)
# ---------------------------------------------------------------------------


class TestRustBackendShim:
    def test_is_available_returns_bool(self):
        result = _rust_backend.is_available()
        assert isinstance(result, bool)

    def test_returns_none_when_causal_py_absent(self):
        """If causal_py is not importable the shim must return None."""
        with patch.object(_rust_backend, "_RUST_AVAILABLE", False):
            result = _rust_backend.refute_bootstrap_rust(
                data=_make_df(),
                target_estimand=_make_estimand(),
                estimate=_make_estimate(),
                num_simulations=10,
            )
        assert result is None

    def test_returns_none_on_missing_column(self):
        """Shim returns None (and falls back) if a column is absent from the df."""
        df = _make_df()
        estimand = _make_estimand(adjustment=("DOES_NOT_EXIST",))
        with patch.object(_rust_backend, "_RUST_AVAILABLE", True):
            result = _rust_backend.refute_bootstrap_rust(
                data=df,
                target_estimand=estimand,
                estimate=_make_estimate(),
                num_simulations=5,
            )
        assert result is None

    def test_returns_none_on_non_numeric_column(self):
        """Shim returns None for categorical columns it cannot convert."""
        df = _make_df()
        df["T"] = df["T"].astype(str)
        estimand = _make_estimand()
        with patch.object(_rust_backend, "_RUST_AVAILABLE", True):
            result = _rust_backend.refute_bootstrap_rust(
                data=df,
                target_estimand=estimand,
                estimate=_make_estimate(),
                num_simulations=5,
            )
        assert result is None

    @pytest.mark.skipif(not _rust_backend.is_available(), reason="causal_py not installed")
    def test_rust_path_returns_array(self):
        """Happy path: returns a numpy array of length num_simulations."""
        df = _make_df(n=300)
        result = _rust_backend.refute_bootstrap_rust(
            data=df,
            target_estimand=_make_estimand(),
            estimate=_make_estimate(value=2.0),
            num_simulations=20,
            random_state=42,
        )
        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.shape == (20,)
        assert np.all(np.isfinite(result))

    @pytest.mark.skipif(not _rust_backend.is_available(), reason="causal_py not installed")
    def test_rust_path_reproducible(self):
        """Same seed produces identical simulation estimates."""
        df = _make_df(n=300)
        kwargs = dict(
            data=df,
            target_estimand=_make_estimand(),
            estimate=_make_estimate(value=2.0),
            num_simulations=15,
            random_state=7,
        )
        r1 = _rust_backend.refute_bootstrap_rust(**kwargs)
        r2 = _rust_backend.refute_bootstrap_rust(**kwargs)
        np.testing.assert_array_equal(r1, r2)


# ---------------------------------------------------------------------------
# refute_bootstrap integration tests
# ---------------------------------------------------------------------------


class TestRefuteBootstrapIntegration:
    """Test that refute_bootstrap returns a well-formed CausalRefutation
    regardless of which backend (Rust or Python) ran."""

    def _refute(self, df, n_sims=10, **kwargs):
        from dowhy.causal_refuter import CausalRefutation

        estimate = _make_estimate(value=2.0)
        estimate.estimator.fit.return_value = None
        estimate.estimator.estimate_effect.return_value = MagicMock(value=2.1)

        result = refute_bootstrap(
            data=df,
            target_estimand=_make_estimand(),
            estimate=estimate,
            num_simulations=n_sims,
            random_state=0,
            **kwargs,
        )
        assert isinstance(result, CausalRefutation)
        assert result.refutation_type == "Refute: Bootstrap Sample Dataset"
        assert np.isfinite(result.new_effect)
        return result

    def test_python_fallback_produces_valid_refutation(self):
        """Force Python path and verify output structure."""
        df = _make_df()
        with patch.object(_rust_backend, "_RUST_AVAILABLE", False):
            self._refute(df)

    @pytest.mark.skipif(not _rust_backend.is_available(), reason="causal_py not installed")
    def test_rust_path_produces_valid_refutation(self):
        """Rust path produces the same CausalRefutation structure."""
        df = _make_df(n=300)
        self._refute(df, n_sims=20)

    @pytest.mark.skipif(not _rust_backend.is_available(), reason="causal_py not installed")
    def test_rust_and_python_agree_on_mean(self):
        """Both backends should produce refutation_mean close to the true effect."""
        df = _make_df(n=400, seed=1)
        est = _make_estimate(value=2.0)
        est.estimator.fit.return_value = None
        est.estimator.estimate_effect.return_value = MagicMock(value=2.0)

        with patch.object(_rust_backend, "_RUST_AVAILABLE", True):
            rust_result = refute_bootstrap(
                data=df, target_estimand=_make_estimand(), estimate=est,
                num_simulations=50, random_state=42,
            )

        with patch.object(_rust_backend, "_RUST_AVAILABLE", False):
            py_result = refute_bootstrap(
                data=df, target_estimand=_make_estimand(), estimate=est,
                num_simulations=50, random_state=42,
            )

        assert abs(rust_result.new_effect - py_result.new_effect) < 0.5
