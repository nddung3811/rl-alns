"""Regression tests for optional wall-clock stopping."""

import pytest
from types import SimpleNamespace

from src.algorithms.adaptive import ALNS_ada
from src.algorithms.classic import ALNS
from src.algorithms.rl.q_assisted import ALNS_Q
from src.algorithms.base_alns import BaseALNS


@pytest.mark.parametrize("algorithm_class", [ALNS, ALNS_ada, ALNS_Q])
def test_solver_stops_on_explicit_time_budget(dataset_small, algorithm_class):
    result = algorithm_class(dataset_small).solve(
        iterations=100,
        time_limit_seconds=1e-9,
    )

    assert result["stopping_reason"] == "time_limit"
    assert result["completed_iterations"] == 0
    assert result["time_limit_seconds"] == pytest.approx(1e-9)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_solver_budget_is_rejected(dataset_small, value):
    with pytest.raises(ValueError, match="finite"):
        BaseALNS.resolve_time_limit_seconds(dataset_small, value)


@pytest.mark.parametrize("variable", ["MAIN_TIME_LIMIT_SECONDS", "MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS"])
def test_nonfinite_environment_budget_is_rejected(monkeypatch, dataset_small, variable):
    monkeypatch.delenv("MAIN_TIME_LIMIT_SECONDS", raising=False)
    monkeypatch.setenv(variable, "nan")
    with pytest.raises(ValueError, match="finite"):
        BaseALNS.resolve_time_limit_seconds(dataset_small)


def test_deadline_uses_monotonic_clock(monkeypatch):
    from src.algorithms import base_alns
    monkeypatch.setattr(base_alns, "time", SimpleNamespace(time=lambda: -1000., perf_counter=lambda: 101.1))
    assert BaseALNS.time_limit_reached(100., 1.)


def test_legacy_zero_budget_disables_cap(dataset_small):
    assert BaseALNS.resolve_time_limit_seconds(dataset_small, 0.) is None

