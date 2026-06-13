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
            if not math.isfinite(value):
                raise ValueError("Time limit must be finite")
            return value if value > 0 else None

        fixed_limit = os.getenv("MAIN_TIME_LIMIT_SECONDS", "").strip()
        if fixed_limit:
            value = float(fixed_limit)
            if not math.isfinite(value):
                raise ValueError("Time limit must be finite")
            return value if value > 0 else None

        per_debris_limit = os.getenv(
            "MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS", ""
        ).strip()
        if not per_debris_limit:
            return None

        value = float(per_debris_limit)
        if not math.isfinite(value):
            raise ValueError("Per-debris time limit must be finite")
        if value <= 0:
            return None
        limit = value * len(getattr(dataset, "debris_indices", []))
        if not math.isfinite(limit):
            raise ValueError("Resolved time limit must be finite")
        return limit

    @staticmethod
    def time_limit_reached(start_time: float, time_limit_seconds: float | None) -> bool:
        return (
            time_limit_seconds is not None
            and time.perf_counter() - start_time >= time_limit_seconds
        )

    @staticmethod
    def _append_sparse_history(
        history: list[dict[str, Any]],
        row: dict[str, Any],
        *,
        improved_best: bool = False,
        force: bool = False,
    ) -> None:
        """Keep only the first, final, and best-improving history rows."""
        if force or improved_best or not history:
            logged_row = dict(row)
            if not history:
                log_reason = "first"
            elif improved_best:
                log_reason = "best_change"
            elif force:
                log_reason = "final"
            else:
                log_reason = "snapshot"
            logged_row["log_reason"] = log_reason
            history.append(logged_row)

    @staticmethod
    def _ensure_final_history(history: list[dict[str, Any]], row: dict[str, Any] | None) -> None:
        if row is None:
            return
        if not history or history[-1].get("iteration") != row.get("iteration"):
            logged_row = dict(row)
            logged_row["log_reason"] = "final"
            history.append(logged_row)

    @staticmethod
    def _phase_bin(iteration: int, total_iterations: int) -> int:
        if total_iterations <= 0:
            return 0
        return min(int(iteration / max(1, total_iterations) * 4), 3)

    @staticmethod
    def _operator_stats_key(
        *,
        action_name: str,
        destroy_name: str,
        repair_name: str,
        phase: int,
        mode: str,
        state: Any = "",
        stagnation_state: Any = "",
        consolidation_state: Any = "",
        pressure_state: Any = "",
    ) -> tuple[Any, ...]:
        return (
            action_name,
            destroy_name,
            repair_name,
            phase,
            mode,
            state,
            stagnation_state,
            consolidation_state,
            pressure_state,
        )

    @staticmethod
    def _record_operator_event(
        stats: dict[tuple[Any, ...], dict[str, Any]],
        *,
        action_name: str,
        destroy_name: str,
        repair_name: str,
        phase: int,
        mode: str,
        state: Any = "",
        stagnation_state: Any = "",
        consolidation_state: Any = "",
        pressure_state: Any = "",
        accepted: bool = False,
        candidate_feasible: bool = False,
        improved_current: bool = False,
        improved_best: bool = False,
        vessel_drop: bool = False,
        infeasible_bridge_accepted: bool = False,
        bridge_recovered: bool = False,
        reward: float = 0.0,
        delta_cost: float = 0.0,
        best_delta: float = 0.0,
    ) -> None:
        key = BaseALNS._operator_stats_key(
            action_name=action_name,
            destroy_name=destroy_name,
            repair_name=repair_name,
            phase=phase,
            mode=mode,
            state=state,
            stagnation_state=stagnation_state,
            consolidation_state=consolidation_state,
            pressure_state=pressure_state,
        )
        row = stats.setdefault(
            key,
            {
                "action_name": action_name,
                "destroy": destroy_name,
                "repair": repair_name,
                "phase": phase,
                "mode": mode,
                "state": state,
                "stagnation_state": stagnation_state,
                "consolidation_state": consolidation_state,
                "pressure_state": pressure_state,
                "selected_count": 0,
                "accepted_count": 0,
                "candidate_feasible_count": 0,
                "current_improve_count": 0,
                "best_improve_count": 0,
                "vessel_drop_count": 0,
                "bridge_accepted_count": 0,
                "bridge_recovered_count": 0,
                "reward_sum": 0.0,
                "delta_cost_sum": 0.0,
                "best_delta_sum": 0.0,
            },
        )
        row["selected_count"] += 1
        row["accepted_count"] += int(bool(accepted))
        row["candidate_feasible_count"] += int(bool(candidate_feasible))
        row["current_improve_count"] += int(bool(improved_current))
        row["best_improve_count"] += int(bool(improved_best))
        row["vessel_drop_count"] += int(bool(vessel_drop))
        row["bridge_accepted_count"] += int(bool(infeasible_bridge_accepted))
        row["bridge_recovered_count"] += int(bool(bridge_recovered))
        row["reward_sum"] += float(reward)
        row["delta_cost_sum"] += float(delta_cost)
        row["best_delta_sum"] += float(best_delta)

    @staticmethod
    def _operator_stats_rows(stats: dict[tuple[Any, ...], dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for row in stats.values():
            selected = max(1, int(row["selected_count"]))
            exported = dict(row)
            exported["accepted_rate"] = row["accepted_count"] / selected
            exported["candidate_feasible_rate"] = row["candidate_feasible_count"] / selected
            exported["current_improve_rate"] = row["current_improve_count"] / selected
            exported["best_improve_rate"] = row["best_improve_count"] / selected
            exported["mean_reward"] = row["reward_sum"] / selected
            exported["mean_delta_cost"] = row["delta_cost_sum"] / selected
            exported["mean_best_delta"] = row["best_delta_sum"] / selected
            rows.append(exported)
        return sorted(
            rows,
            key=lambda row: (
                str(row["phase"]),
                str(row["state"]),
                str(row["mode"]),
                str(row["action_name"]),
            ),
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
