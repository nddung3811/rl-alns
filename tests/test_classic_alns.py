"""Regression tests for baseline ALNS."""

from src.algorithms.classic import ALNS
from src.utils.fitness import solution_is_feasible


def test_classic_alns_smoke(dataset_small, expected_result_schema):
    algorithm = ALNS(dataset_small)

    assert algorithm.actions
    assert all(callable(action[1]) and callable(action[2]) for action in algorithm.actions)

    result = algorithm.solve(iterations=1)

    assert expected_result_schema <= result.keys()
    assert result["execution_time"] >= 0
    assert result["final_solution"] is not None
    assert solution_is_feasible(result["final_routes"], dataset_small)


def test_simulated_annealing_accepts_improvement():
    assert ALNS.accept(new_cost=10.0, old_cost=20.0, temperature=1.0)
