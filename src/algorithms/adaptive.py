"""Adaptive ALNS variant with operator weight updates."""

from __future__ import annotations

import random
import time
import math
from copy import deepcopy
from typing import Any

import config

from src.utils.fitness import solution_is_feasible
from src.utils.initialization import construct_initial_solution

from .base_alns import BaseALNS
from src.operators.destroy import (
    neighbor_graph_removal,
    random_removal,
    shaw_removal,
    temporal_outlier_removal,
    update_neighbor_graph,
    worst_removal,
)
from .evaluation import evaluate_solution
from src.operators.repair import greedy_insert, regret_insert, smart_regret_insert


class ALNS_ada(BaseALNS):
    """ALNS variant with adaptive operator weights."""

    def __init__(self, dataset: Any):
        super().__init__(dataset=dataset, elite_size=config.ALNS_BASE_CONFIG["elite_size"])
        self.destroy_ops = ["random", "shaw", "worst", "neighbor_graph", "temporal_outlier"]
        self.repair_ops = [
            greedy_insert,
            regret_insert,
            smart_regret_insert,
        ]
        self.destroy_strength = getattr(config, "ALNS_DESTROY_STRENGTHS", [0.1, 0.15, 0.2, 0.25])
        self.destroy_weights = [1.0] * len(self.destroy_ops)
        self.repair_weights = [1.0] * len(self.repair_ops)
        self.rho = config.ALNS_ADA_CONFIG["rho"]

    @staticmethod
    def weighted_choice(items, weights):
        total = sum(weights)
        threshold = random.uniform(0, total)
        cumulative = 0.0
        for item, weight in zip(items, weights):
            cumulative += weight
            if threshold <= cumulative:
                return item
        return items[-1]

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def apply_destroy(self, op_name, solution, iteration=0, best_cost=float("inf"), q=None):
        n_nodes = len(solution.all_nodes())
        if n_nodes == 0:
            return []

        if q is None:
            q = random.randint(1, max(2, int(0.2 * n_nodes)))

        if op_name == "random":
            return random_removal(solution, q)
        if op_name == "shaw":
            return shaw_removal(solution, self.dataset, q, self.relatedness_matrix)
        if op_name == "worst":
            return worst_removal(solution, self.dataset, evaluate_solution, q)
        if op_name == "neighbor_graph":
            return neighbor_graph_removal(solution, self.dataset, self.neighbor_graph, q, best_cost)
        if op_name == "temporal_outlier":
            return temporal_outlier_removal(solution, self.dataset, q)
        raise ValueError(f"Unknown destroy operator: {op_name}")

    def solve(self, iterations=None, **kwargs):
        if iterations is None:
            iterations = config.ALNS_ADA_CONFIG["iterations"]

        t0 = time.time()
        solution = self.initial_solution()
        initial_solution = solution.copy()
        initial_cost = solution.cost
        best_feasible_solution = None
        best_feasible_cost = float("inf")
        elite_pool = []
        cost_history = []
        best_iter = 0
        temperature = config.ALNS_ADA_CONFIG["initial_temperature"]

        if solution_is_feasible(solution.routes, self.dataset):
            best_feasible_solution = deepcopy(solution)
            best_feasible_cost = solution.cost
            self._store_elite(elite_pool, solution)

        for iteration in range(iterations):
            old_cost = solution.cost
            prev_best_feasible_cost = best_feasible_cost
            candidate = solution.copy()

            destroy_name = self.weighted_choice(self.destroy_ops, self.destroy_weights)
            repair_op = self.weighted_choice(self.repair_ops, self.repair_weights)
            n_nodes = len(candidate.all_nodes())
            strength = random.choice(self.destroy_strength) if n_nodes > 0 else 0.0
            q = int(max(1, strength * n_nodes)) if n_nodes > 0 else 0

            removed = self.apply_destroy(
                destroy_name,
                candidate,
                iteration=iteration,
                best_cost=best_feasible_cost,
                q=q,
            )
            self._prepare_repair_context(solution, candidate, removed, destroy_name)
            candidate = repair_op(candidate, self.dataset, evaluate_solution, removed)
            evaluate_solution(candidate, self.dataset)

            candidate_cost = candidate.cost
            candidate_is_feasible = solution_is_feasible(candidate.routes, self.dataset)
            improved_best_feasible = False

            if candidate_is_feasible:
                if candidate_cost < prev_best_feasible_cost:
                    best_feasible_solution = deepcopy(candidate)
                    best_feasible_cost = candidate_cost
                    best_iter = iteration
                    improved_best_feasible = True
                self._store_elite(elite_pool, candidate)

            accepted = False
            if self.accept(candidate.cost, solution.cost, temperature):
                solution = candidate
                accepted = True

            if accepted and candidate_is_feasible and candidate_cost <= 1.05 * best_feasible_cost:
                update_neighbor_graph(self.neighbor_graph, candidate, candidate_cost)

            reward = 0.5
            if improved_best_feasible:
                reward = 8
            elif candidate_is_feasible and candidate_cost < old_cost:
                reward = 5
            elif candidate_cost < old_cost:
                reward = 3
            elif accepted:
                reward = 1

            destroy_idx = self.destroy_ops.index(destroy_name)
            repair_idx = self.repair_ops.index(repair_op)
            self.destroy_weights[destroy_idx] = (1 - self.rho) * self.destroy_weights[destroy_idx] + self.rho * reward
            self.repair_weights[repair_idx] = (1 - self.rho) * self.repair_weights[repair_idx] + self.rho * reward

            temperature *= config.ALNS_ADA_CONFIG["cooling_rate"]

            if iteration - best_iter >= config.ALNS_ADA_CONFIG["restart_stagnation"] and elite_pool:
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    temperature = max(temperature, config.ALNS_ADA_CONFIG["restart_temperature_floor"])
                    best_iter = iteration

            if iteration > 0 and iteration % 500 == 0:
                self.neighbor_graph *= 0.995

            cost_history.append({
                "iteration": iteration,
                "time_elapsed": time.time() - t0,
                "cost": candidate_cost if candidate_is_feasible else float("inf"),
                "best_cost": best_feasible_cost,
                "old_cost": old_cost,
                "candidate_cost": candidate_cost,
                "best_before": prev_best_feasible_cost,
                "best_after": best_feasible_cost,
                "destroy": destroy_name,
                "repair": repair_op.__name__,
                "strength": strength,
                "q": q,
                "accepted": accepted,
                "candidate_feasible": candidate_is_feasible,
                "improved_best": improved_best_feasible,
                "reward": reward,
                "delta_cost": old_cost - candidate_cost if candidate_is_feasible else float("-inf"),
                "best_delta": prev_best_feasible_cost - best_feasible_cost if improved_best_feasible and math.isfinite(prev_best_feasible_cost) else 0.0,
                "destroy_weight": self.destroy_weights[destroy_idx],
                "repair_weight": self.repair_weights[repair_idx],
            })

            if iteration % 50 == 0:
                print(f"{iteration} | best={best_feasible_cost:.2f} | {destroy_name} + {repair_op.__name__}")

        exec_time = time.time() - t0
        print("best feasible cost:", best_feasible_cost)

        if best_feasible_solution is None:
            print("WARNING: no feasible solution found")
            return {
                "initial_solution": initial_solution,
                "initial_cost": initial_cost,
                "final_solution": None,
                "final_cost": float("inf"),
                "final_routes": [],
                "execution_time": exec_time,
                "cost_history": cost_history,
            }

        return {
            "initial_solution": initial_solution,
            "initial_cost": initial_cost,
            "final_solution": best_feasible_solution,
            "final_cost": best_feasible_cost,
            "final_routes": best_feasible_solution.routes,
            "execution_time": exec_time,
            "cost_history": cost_history,
        }


__all__ = ["ALNS_ada"]
