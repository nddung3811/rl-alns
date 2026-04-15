"""
Concrete algorithm runners for ALNS variants.
"""

from dataclasses import asdict, is_dataclass
import time
import logging
from typing import Dict, Any

from src.core.pipeline import ExperimentConfig, ClassicAlgorithmRunner, RLAlgorithmRunner
from src.algorithms.adaptive import ALNS_ada
from src.algorithms.classic import ALNS
from src.algorithms.sarsa import ALNS_SARSA

logger = logging.getLogger(__name__)


def _to_result_dict(result: Any) -> Dict[str, Any]:
    """Normalize runner outputs to dictionaries."""
    if isinstance(result, dict):
        return result
    if is_dataclass(result):
        return asdict(result)
    if hasattr(result, "__dict__"):
        return dict(result.__dict__)
    raise TypeError(f"Unsupported result type: {type(result)!r}")


class ClassicALNSRunner(ClassicAlgorithmRunner):
    """Runner for classic ALNS algorithm."""

    def _execute_solving(self) -> Dict[str, Any]:
        """Run classic ALNS."""
        alns = ALNS(self.dataset)
        
        start_time = time.time()
        result = alns.solve(
            iterations=self.config.iterations_per_episode,
        )
        result['execution_time'] = time.time() - start_time
        
        return result


class ADARunner(ClassicAlgorithmRunner):
    """Runner for ALNS with Adaptive Diversity Adjustment."""

    def _execute_solving(self) -> Dict[str, Any]:
        """Run ALNS-Ada."""
        alns_ada = ALNS_ada(self.dataset)
        
        start_time = time.time()
        result = alns_ada.solve(
            iterations=self.config.iterations_per_episode,
        )
        result['execution_time'] = time.time() - start_time
        
        return result


class SARSARunner(RLAlgorithmRunner):
    """Runner for ALNS with SARSA reinforcement learning."""

    def _execute_training(self) -> Dict[str, Any]:
        """Run ALNS-SARSA with training."""
        from src.services.training import SarsaTrainer
        
        trainer = SarsaTrainer(
            dataset=self.dataset,
            seeds=self.config.num_seeds,
            episodes=self.config.num_episodes,
            iterations=self.config.iterations_per_episode,
            base_seed=self.config.base_seed,
        )
        
        result = trainer.train(
            save_q_table=True,
            diagnostics_label=self.config.dataset_name,
        )

        return _to_result_dict(result)


class QlearningRunner(RLAlgorithmRunner):
    """Runner for ALNS with Q-Learning reinforcement learning."""

    def _execute_training(self) -> Dict[str, Any]:
        """Run ALNS-Q with training."""
        from src.services.training import QLearningTrainer
        
        trainer = QLearningTrainer(
            dataset=self.dataset,
            seeds=self.config.num_seeds,
            episodes=self.config.num_episodes,
            iterations=self.config.iterations_per_episode,
            base_seed=self.config.base_seed,
        )
        
        result = trainer.train(
            save_q_table=True,
            diagnostics_label=self.config.dataset_name,
        )

        return _to_result_dict(result)
