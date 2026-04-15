"""Shared abstractions for ALNS-family algorithms.

This module defines the common interface and reusable helpers for ALNS
variants. The current project still keeps some legacy concrete algorithm
implementations for compatibility, but new code should build from this module.
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any, Sequence

import numpy as np

from .destroy import build_relatedness_matrix


class BaseALNS(ABC):
    """Common state shared by ALNS variants."""

    def __init__(self, dataset: Any, elite_size: int) -> None:
        self.dataset = dataset
        self.relatedness_matrix = build_relatedness_matrix(dataset)
        self.neighbor_graph = np.full((dataset.n_points, dataset.n_points), float("inf"))
        self.elite_size = elite_size

    def _solution_signature(self, solution: Any) -> tuple:
        normalized = [tuple(route) for route in solution.routes if route]
        normalized.sort()
        return tuple(normalized)

    def _store_elite(self, elite_pool: list[dict[str, Any]], solution: Any) -> None:
        signature = self._solution_signature(solution)
        for item in elite_pool:
            if item["signature"] == signature:
                if solution.cost < item["cost"]:
                    item["solution"] = self.copy_solution(solution)
                    item["cost"] = solution.cost
                break
        else:
            elite_pool.append({
                "signature": signature,
                "solution": self.copy_solution(solution),
                "cost": solution.cost,
            })

        elite_pool.sort(key=lambda x: x["cost"])
        del elite_pool[self.elite_size:]

    def _restart_from_elite(self, elite_pool: Sequence[dict[str, Any]]) -> Any | None:
        if not elite_pool:
            return None
        return self.copy_solution(random.choice(list(elite_pool))["solution"])

    @staticmethod
    def copy_solution(solution: Any) -> Any:
        """Copy a solution while preserving legacy implementations."""
        if hasattr(solution, "copy"):
            return solution.copy()
        return deepcopy(solution)

    @staticmethod
    def accept(new_cost: float, old_cost: float, temperature: float) -> bool:
        """Simulated annealing acceptance rule."""
        if new_cost < old_cost:
            return True
        probability = math.exp(-(new_cost - old_cost) / temperature)
        return random.random() < probability

    @abstractmethod
    def solve(self, iterations: int | None = None, **kwargs: Any) -> dict[str, Any]:
        """Solve one ALNS run."""

