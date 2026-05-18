"""SARSA-based ALNS variant."""

from __future__ import annotations

from .q_learning import ALNS_Q
from .rl.tabular_base import QLearningOperatorSelector


class SARSAOperatorSelector(QLearningOperatorSelector):
    def __init__(self, *args, **kwargs):
        kwargs.pop("update_rule", None)
        super().__init__(*args, **kwargs)

    def update(self, state, action_id, reward, next_state):
        self.visits[state, action_id] += 1
        self.sum_rewards[state, action_id] += reward
        next_action_id = self.select_action(next_state)["action_id"]
        td_target = reward + self.gamma * float(self.Q[next_state, next_action_id])
        td_error = td_target - self.Q[state, action_id]
        if getattr(self, "eligibility_lambda", 0.0) > 0.0:
            self.traces[state, action_id] += 1.0
            self.Q += self.alpha * td_error * self.traces
            self.traces *= self.gamma * self.eligibility_lambda
        else:
            self.Q[state, action_id] += self.alpha * td_error
        return float(td_error)


class ALNS_SARSA(ALNS_Q):
    """RL ALNS using SARSA updates."""

    selector_class = SARSAOperatorSelector


__all__ = ["ALNS_SARSA", "SARSAOperatorSelector"]
