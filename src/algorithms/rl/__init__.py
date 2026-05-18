"""RL algorithm package with clear module boundaries.

- operator_utils: shared RL state/action utilities
- tabular_base: tabular Q-learning ALNS baseline
- online_q: online-Q paper-style variant
- research: exploratory RL variants (family/direct)
"""

from .operator_utils import (
    ONLINE_STATE_COUNT,
    TRAINVAL_STATE_COUNT,
    choose_destroy_q,
    compute_state,
    compute_trainval_state,
    curated_actions,
    edge_diversity,
    route_edges,
)
from .tabular_base import QLearningDiagnostics, QLearningOperatorSelector, RLBaseALNS
from .online_q import ALNS_RL_OnlinePaperQ, ALNS_Q_OnlinePaper, OnlineQConfig, OnlineQLearningSelector
from .research import ALNS_RL_Direct, ALNS_RL_Family

__all__ = [
    "curated_actions",
    "compute_state",
    "compute_trainval_state",
    "ONLINE_STATE_COUNT",
    "TRAINVAL_STATE_COUNT",
    "choose_destroy_q",
    "edge_diversity",
    "route_edges",
    "QLearningDiagnostics",
    "QLearningOperatorSelector",
    "RLBaseALNS",
    "OnlineQConfig",
    "OnlineQLearningSelector",
    "ALNS_RL_OnlinePaperQ",
    "ALNS_Q_OnlinePaper",
    "ALNS_RL_Direct",
    "ALNS_RL_Family",
]
