"""Regression tests for optional wall-clock stopping."""

import pytest

from src.algorithms.adaptive import ALNS_ada
from src.algorithms.classic import ALNS
from src.algorithms.rl.q_assisted import ALNS_Q


@pytest.mark.parametrize("algorithm_class", [ALNS, ALNS_ada, ALNS_Q])
def test_solver_stops_on_explicit_time_budget(dataset_small, algorithm_class):
    result = algorithm_class(dataset_small).solve(
        iterations=100,
        time_limit_seconds=1e-9,
    )

    assert result["stopping_reason"] == "time_limit"
    assert result["completed_iterations"] == 0
    assert result["time_limit_seconds"] == pytest.approx(1e-9)

