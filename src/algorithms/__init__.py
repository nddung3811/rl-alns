"""Algorithm entry points for ALNS variants."""

from .adaptive import ALNS_ada
from .adaptive_paper import ALNS_ada_paper
from .base_alns import BaseALNS
from .classic import ALNS
from .q_learning import ALNS_Q, QLearningOperatorSelector
from .rl_research import ALNS_RL_Direct, ALNS_RL_Family
from .rl_base import QLearningDiagnostics
from .sarsa import ALNS_SARSA, SARSAOperatorSelector

try:
    from .q_lite import ALNS_Q_Lite, LiteQLearningOperatorSelector
except ModuleNotFoundError:
    ALNS_Q_Lite = None
    LiteQLearningOperatorSelector = None

__all__ = [
    "BaseALNS",
    "ALNS",
    "ALNS_ada",
    "ALNS_ada_paper",
    "ALNS_Q",
    "ALNS_RL_Family",
    "ALNS_RL_Direct",
    "ALNS_SARSA",
    "QLearningOperatorSelector",
    "SARSAOperatorSelector",
    "QLearningDiagnostics",
]

if ALNS_Q_Lite is not None:
    __all__.append("ALNS_Q_Lite")
if LiteQLearningOperatorSelector is not None:
    __all__.append("LiteQLearningOperatorSelector")
