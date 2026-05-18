"""Q-learning based ALNS variant.

This file exports the train-val-test tabular RL-ALNS. The online variant keeps
its compact 12-state controller in ``src.algorithms.rl.online_q``; this class
uses the richer train/validation state from ``tabular_base``.
"""

from __future__ import annotations

from .rl.tabular_base import QLearningOperatorSelector, RLBaseALNS


class ALNS_Q(RLBaseALNS):
    """RL ALNS using Softmax updates on the richer train-val-test MDP."""

    selector_class = QLearningOperatorSelector


__all__ = ["ALNS_Q", "QLearningOperatorSelector"]
