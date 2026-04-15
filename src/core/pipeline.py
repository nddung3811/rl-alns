"""
Core pipeline abstractions for ALNS-RL experiments.

Provides base classes for configuring and executing algorithm runs
with consistent interface across different ALNS variants.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    dataset_name: str
    algorithm_name: str
    dataset: Optional[Any] = None
    num_runs: int = 1
    num_seeds: int = 3
    num_episodes: int = 5
    iterations_per_episode: int = 4000
    base_seed: Optional[int] = None
    output_dir: Optional[Path] = None
    save_diagnostics: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    def require_dataset(self) -> Any:
        """Return the bound dataset or raise a clear error."""
        if self.dataset is None:
            raise ValueError(
                f"ExperimentConfig for '{self.algorithm_name}' is missing a dataset."
            )
        return self.dataset


class AlgorithmRunner(ABC):
    """Base class for running any ALNS algorithm variant."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    @property
    def dataset(self) -> Any:
        """Resolved dataset bound to this runner."""
        return self.config.require_dataset()

    @abstractmethod
    def run(self) -> Dict[str, Any]:
        """
        Execute the algorithm.
        
        Returns:
            Dictionary with experiment results including:
            - best_result: Best solution found
            - episode_results: Results for each episode
            - execution_time: Total execution time
            - output_paths: Paths to saved artifacts
        """
        pass

    def _prepare_output_dir(self) -> Path:
        """Ensure output directory exists."""
        if self.config.output_dir is None:
            self.config.output_dir = Path("results") / self.config.algorithm_name
        
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir


class RLAlgorithmRunner(AlgorithmRunner):
    """Base for RL-based algorithms (Q-Learning, SARSA)."""

    def run(self) -> Dict[str, Any]:
        """Execute RL-based algorithm with standard setup."""
        output_dir = self._prepare_output_dir()
        self.logger.info(
            f"Running {self.config.algorithm_name} on {self.config.dataset_name}"
        )
        
        # Subclasses implement actual logic
        result = self._execute_training()
        result['output_paths'] = {'base_dir': str(output_dir)}
        
        return result

    @abstractmethod
    def _execute_training(self) -> Dict[str, Any]:
        """Implement training logic in subclass."""
        pass


class ClassicAlgorithmRunner(AlgorithmRunner):
    """Base for classic algorithms (ALNS, ALNS-Ada)."""

    def run(self) -> Dict[str, Any]:
        """Execute classic algorithm."""
        output_dir = self._prepare_output_dir()
        self.logger.info(
            f"Running {self.config.algorithm_name} on {self.config.dataset_name}"
        )
        
        result = self._execute_solving()
        result['output_paths'] = {'base_dir': str(output_dir)}
        
        return result

    @abstractmethod
    def _execute_solving(self) -> Dict[str, Any]:
        """Implement solving logic in subclass."""
        pass


class ExperimentPipeline:
    """Orchestrates a complete experiment with multiple runs and datasets."""

    def __init__(self, configs: List[ExperimentConfig]):
        self.configs = configs
        self.logger = logging.getLogger(__name__)
        self.results = []

    def run_all(self) -> Dict[str, Any]:
        """
        Execute all configured experiments.
        
        Returns:
            Aggregated results from all experiments
        """
        for config in self.configs:
            self.logger.info(f"Starting experiment: {config.algorithm_name} on {config.dataset_name}")
            runner = self._get_runner(config)
            result = runner.run()
            self.results.append(result)
        
        return self._aggregate_results()

    @abstractmethod
    def _get_runner(self, config: ExperimentConfig) -> AlgorithmRunner:
        """Factory method to create appropriate runner for config."""
        pass

    def _aggregate_results(self) -> Dict[str, Any]:
        """Aggregate results from all experiments."""
        return {
            'experiments': self.results,
            'num_experiments': len(self.results),
        }
