"""Q-learning based ALNS variant."""

from __future__ import annotations

from .rl_base import QLearningOperatorSelector, RLBaseALNS


class ALNS_Q(RLBaseALNS):
    """RL ALNS using Q-learning updates."""

    selector_class = QLearningOperatorSelector


__all__ = ["ALNS_Q", "QLearningOperatorSelector"]
