"""Regression tests for the Q-learning-assisted ALNS used in the thesis."""

import numpy as np

from src.algorithms.rl.q_assisted import QAssistedALNS, QLearningActionSelector
from src.utils.fitness import solution_is_feasible


def test_q_selector_update_changes_q_value():
    selector = QLearningActionSelector(n_states=2, n_actions=3, q_noise=0.0)

    before = selector.Q[0, 1]
    selector.update(state=0, action_id=1, reward=2.0, next_state=1)

    assert selector.Q.shape == (2, 3)
    assert selector.Q[0, 1] > before


def test_q_assisted_alns_smoke(dataset_small, expected_result_schema):
    algorithm = QAssistedALNS(dataset_small)

    assert algorithm.n_actions == len(algorithm.actions)
    assert algorithm.selector.Q.shape == (algorithm.n_states, algorithm.n_actions)

    result = algorithm.solve(iterations=1)

    assert expected_result_schema <= result.keys()
    assert result["final_solution"] is not None
    assert len(result["cost_history"]) == 1
    assert np.isfinite(algorithm.selector.Q).all()
    assert solution_is_feasible(result["final_routes"], dataset_small)


