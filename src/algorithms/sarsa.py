"""SARSA-based ALNS variant."""

from __future__ import annotations

from .q_learning import ALNS_Q
from .rl.tabular_base import QLearningOperatorSelector


class SARSAOperatorSelector(QLearningOperatorSelector):
    """Selector with SARSA update rule."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("update_rule", "sarsa")
        super().__init__(*args, **kwargs)


class ALNS_SARSA(ALNS_Q):
    """RL ALNS using SARSA updates."""

    selector_class = SARSAOperatorSelector


__all__ = ["ALNS_SARSA", "SARSAOperatorSelector"]
