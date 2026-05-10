"""Q-learning based ALNS variant.

This file exports the 27-state, 8-action Softmax RL-ALNS.
"""

from __future__ import annotations

from .rl.tabular_base import QLearningOperatorSelector, RLBaseALNS


class ALNS_Q(RLBaseALNS):
    """RL ALNS using Softmax updates on a 27-state MDP."""

    selector_class = QLearningOperatorSelector


__all__ = ["ALNS_Q", "QLearningOperatorSelector"]
