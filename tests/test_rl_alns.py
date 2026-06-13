"""Regression tests for the Q-learning-assisted ALNS used in the thesis."""

import numpy as np
import pytest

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


@pytest.mark.parametrize("field,value", [
    ("Q", np.full((2, 3), np.nan)),
    ("Q", np.ones((2, 3), dtype=complex)),
    ("tau", np.array([np.nan])), ("tau", np.array([0.])),
    ("tau", np.array([.5, .7])),
])
def test_bad_checkpoint_is_rejected_without_partial_state_change(tmp_path, field, value):
    selector = QLearningActionSelector(n_states=2, n_actions=3, q_noise=0.)
    before, tau = selector.Q.copy(), selector.softmax_tau
    values = {"Q": np.ones((2, 3)), "tau": np.array([.8])}
    values[field] = value
    path = tmp_path / "bad.npz"
    np.savez(path, **values)
    with pytest.raises(ValueError, match="checkpoint"):
        selector.load(path)
    np.testing.assert_array_equal(selector.Q, before)
    assert selector.softmax_tau == tau
    path.unlink()  # The checkpoint handle must be closed even on rejection.


def test_legacy_integer_checkpoint_remains_learnable(tmp_path):
    selector = QLearningActionSelector(n_states=2, n_actions=3, q_noise=0.)
    path = tmp_path / "old.npz"
    np.savez(path, Q=np.ones((2, 3), dtype=int))
    assert selector.load(path)
    selector.update(0, 1, 2., 1)
    assert selector.Q[0, 1] > 1.
    assert selector.Q[0, 1] < 2.
    path.unlink()


def test_checkpoint_shape_mismatch_keeps_previous_state(tmp_path):
    selector = QLearningActionSelector(n_states=2, n_actions=3, q_noise=0.)
    path = tmp_path / "other.npz"
    np.savez(path, Q=np.ones((3, 3)), tau=np.array([.7]))
    assert not selector.load(path)
    assert not selector.Q.any()


