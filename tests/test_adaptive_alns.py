"""Regression tests for adaptive ALNS."""

from src.algorithms.adaptive import ALNS_ada
from src.utils.fitness import solution_is_feasible


def test_adaptive_alns_smoke(dataset_small, expected_result_schema):
    algorithm = ALNS_ada(dataset_small)
    initial_weights = algorithm.action_weights[:]

    assert len(initial_weights) == len(algorithm.actions)
    assert all(weight > 0 for weight in initial_weights)

    result = algorithm.solve(iterations=1)

    assert expected_result_schema <= result.keys()
    assert result["final_solution"] is not None
    assert solution_is_feasible(result["final_routes"], dataset_small)
    assert len(result["cost_history"]) == 1
    assert result["cost_history"][0]["action_weight"] > 0


def test_weighted_choice_index_returns_valid_index():
    assert ALNS_ada.weighted_choice_index([0.0, 1.0, 0.0]) == 1
