"""Shared abstractions for ALNS-family algorithms.

This module defines the common interface and reusable helpers for ALNS
variants. New concrete implementations should build from this module.
"""

from __future__ import annotations

import math
import os
import random
import time
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any, Sequence

import numpy as np

from src.operators.destroy import build_relatedness_matrix
from src.utils.fitness import reset_route_caches


class BaseALNS(ABC):
    """Common state shared by ALNS variants."""

    def __init__(self, dataset: Any, elite_size: int) -> None:
        self.dataset = dataset
        reset_route_caches(dataset)
        self.relatedness_matrix = build_relatedness_matrix(dataset)
        self.neighbor_graph = np.full((dataset.n_points, dataset.n_points), float("inf"))
        self.elite_size = elite_size

    @staticmethod
    def resolve_time_limit_seconds(dataset: Any, explicit: Any = None) -> float | None:
        """Resolve an optional wall-clock limit while preserving legacy runs."""
        if explicit is not None:
            value = float(explicit)
            return value if value > 0 else None

        fixed_limit = os.getenv("MAIN_TIME_LIMIT_SECONDS", "").strip()
        if fixed_limit:
            value = float(fixed_limit)
            return value if value > 0 else None

        per_debris_limit = os.getenv(
            "MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS", ""
        ).strip()
        if not per_debris_limit:
            return None

        value = float(per_debris_limit)
        if value <= 0:
            return None
        return value * len(getattr(dataset, "debris_indices", []))

    @staticmethod
    def time_limit_reached(start_time: float, time_limit_seconds: float | None) -> bool:
        return (
            time_limit_seconds is not None
            and time.time() - start_time >= time_limit_seconds
        )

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
        """Copy a solution without assuming a concrete solution class."""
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

    @staticmethod
    def _build_original_route_map(solution: Any) -> dict[int, dict[str, Any]]:
        original_map: dict[int, dict[str, Any]] = {}
        for route_idx, route in enumerate(solution.routes):
            for idx, node in enumerate(route):
                original_map[node] = {
                    "route": route_idx,
                    "prev": route[idx - 1] if idx > 0 else None,
                    "next": route[idx + 1] if idx < len(route) - 1 else None,
                }
        return original_map

    def _prepare_repair_context(
        self,
        solution_before_destroy: Any,
        candidate_after_destroy: Any,
        removed: list[int],
        destroy_name: str,
    ) -> None:
        removed = list(removed or [])
        original_map = self._build_original_route_map(solution_before_destroy)
        candidate_after_destroy._removed_context = {
            node: original_map[node]
            for node in removed
            if node in original_map
        }
        candidate_after_destroy._destroy_size = len(removed)
        candidate_after_destroy._destroy_name = destroy_name

    @abstractmethod
    def solve(self, iterations: int | None = None, **kwargs: Any) -> dict[str, Any]:
        """Solve one ALNS run."""
