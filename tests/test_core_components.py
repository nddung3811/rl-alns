"""Regression tests for the current ALNS core components."""

from src.algorithms.evaluation import evaluate_solution
from src.algorithms.solution import Solution
from src.operators.destroy import random_removal
from src.operators.repair import greedy_insert
from src.utils.fitness import solution_is_feasible
from src.utils.initialization import construct_initial_solution


def test_solution_copy_is_independent():
    solution = Solution([[1, 2], [3]])
    solution.cost = 12.5

    copied = solution.copy()
    copied.routes[0].append(4)

    assert copied.cost == solution.cost
    assert solution.routes == [[1, 2], [3]]
    assert copied.all_nodes() == [1, 2, 4, 3]


def test_evaluation_is_deterministic(dataset_small):
    first = Solution([[1, 2], [3, 4]])
    second = Solution([[1, 2], [3, 4]])

    evaluate_solution(first, dataset_small)
    evaluate_solution(second, dataset_small)

    assert first.cost > 0
    assert first.cost == second.cost


def test_destroy_and_repair_restore_removed_nodes(dataset_small):
    solution = construct_initial_solution(dataset_small, evaluate_solution)
    expected_nodes = set(solution.all_nodes())
    candidate = solution.copy()

    removed = random_removal(candidate, q=3)
    assert len(removed) == 3
    assert not set(removed) & set(candidate.all_nodes())

    repaired = greedy_insert(candidate, dataset_small, evaluate_solution, removed)
    assert set(repaired.all_nodes()) == expected_nodes


def test_initial_solution_covers_all_debris(dataset_small):
    solution = construct_initial_solution(dataset_small, evaluate_solution)

    assert set(solution.all_nodes()) == set(dataset_small.debris_indices)
    assert solution_is_feasible(solution.routes, dataset_small)
