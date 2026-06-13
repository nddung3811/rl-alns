"""Adaptive ALNS variant using the same operator pool as RL."""

from __future__ import annotations

import math
import random
import time
from copy import deepcopy
from typing import Any

import config

from src.operators.destroy import update_neighbor_graph
from src.utils.fitness import solution_is_feasible
from src.utils.initialization import construct_initial_solution

from .base_alns import BaseALNS
from .evaluation import evaluate_solution
from .rl.operator_selection import curated_actions, route_edges


class ALNS_ada(BaseALNS):
    """ALNS variant with adaptive roulette over the RL action pool."""

    def __init__(self, dataset: Any):
        super().__init__(dataset=dataset, elite_size=config.ALNS_BASE_CONFIG["elite_size"])
        self.actions = curated_actions()
        self.action_weights = [1.0] * len(self.actions)
        self.destroy_strength = getattr(config, "ALNS_DESTROY_STRENGTHS", [0.10, 0.15, 0.20, 0.25])
        self.rho = config.ALNS_ADA_CONFIG["rho"]

    @staticmethod
    def weighted_choice_index(weights):
        total = sum(weights)
        if total <= 0:
            return random.randrange(len(weights))
        threshold = random.uniform(0.0, total)
        cumulative = 0.0
        for idx, weight in enumerate(weights):
            cumulative += weight
            if threshold <= cumulative:
                return idx
        return len(weights) - 1

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def _apply_destroy(self, destroy_op, candidate, q, best_feasible_cost):
        name = destroy_op.__name__
        if name == "weak_route_removal":
            return destroy_op(candidate, self.dataset)
        if name == "route_removal":
            return destroy_op(candidate)
        if name == "neighbor_graph_removal":
            return destroy_op(candidate, self.dataset, self.neighbor_graph, q, best_feasible_cost)
        if name == "shaw_removal":
            return destroy_op(candidate, self.dataset, q, self.relatedness_matrix)
        if name in {"worst_removal", "fuel_marginal_removal"}:
            return destroy_op(candidate, self.dataset, evaluate_solution, q)
        if name == "random_removal":
            return destroy_op(candidate, q)
        return destroy_op(candidate, self.dataset, q)

    def solve(self, iterations=None, **kwargs):
        if iterations is None:
            iterations = config.ALNS_ADA_CONFIG["iterations"]
        time_limit_seconds = self.resolve_time_limit_seconds(
            self.dataset, kwargs.get("time_limit_seconds")
        )
        log_every = max(1, int(getattr(config, "PROGRESS_LOG_EVERY", 500)))

        t0 = time.perf_counter()
        solution = self.initial_solution()
        initial_solution = solution.copy()
        initial_cost = solution.cost
        best_feasible_solution = None
        best_feasible_cost = float("inf")
        elite_pool = []
        cost_history = []
        last_history_row = None
        operator_stats = {}
        completed_iterations = 0
        best_iter = 0
        temperature = config.ALNS_ADA_CONFIG["initial_temperature"]
        stopping_reason = "iteration_limit"

        if solution_is_feasible(solution.routes, self.dataset):
            best_feasible_solution = deepcopy(solution)
            best_feasible_cost = solution.cost
            self._store_elite(elite_pool, solution)

        for iteration in range(iterations):
            if self.time_limit_reached(t0, time_limit_seconds):
                stopping_reason = "time_limit"
                break
            old_cost = solution.cost
            prev_best_feasible_cost = best_feasible_cost
            old_routes = [r[:] for r in solution.routes]
            old_edges = route_edges(old_routes)
            original_routes = {node: ri for ri, route in enumerate(old_routes) for node in route}
            candidate = solution.copy()

            action_idx = self.weighted_choice_index(self.action_weights)
            action_name, destroy_op, repair_op = self.actions[action_idx]
            n_nodes = len(candidate.all_nodes())
            strength = random.choice(self.destroy_strength) if n_nodes > 0 else 0.0
            q = int(max(1, strength * n_nodes)) if n_nodes > 0 else 0
            if n_nodes > 0:
                q_min = max(4, getattr(config, "DESTROY_Q_MIN_ABS", 5))
                q_max = min(n_nodes, max(q_min, getattr(config, "DESTROY_Q_MAX_ABS", 9)))
                q_min = min(q_min, q_max)
                q = max(q_min, min(q_max, q))
            if destroy_op.__name__ == "boundary_removal":
                q = max(4, min(7, q))
            if destroy_op.__name__ == "load_balanced_removal":
                q = max(3, min(6, q))
            if destroy_op.__name__ == "route_pair_tail_removal":
                q = max(4, min(6, q))
            if destroy_op.__name__ == "feasibility_repair_removal":
                q = max(2, min(5, q))

            removed = self._apply_destroy(destroy_op, candidate, q, best_feasible_cost)
            self._prepare_repair_context(solution, candidate, removed, destroy_op.__name__)
            candidate = repair_op(
                candidate,
                self.dataset,
                evaluate_solution,
                removed,
                original_routes=original_routes,
                old_edges=old_edges,
                old_cost=old_cost,
            )
            evaluate_solution(candidate, self.dataset)

            candidate_cost = candidate.cost
            candidate_is_feasible = solution_is_feasible(candidate.routes, self.dataset)
            improved_best_feasible = False
            old_used = sum(1 for route in old_routes if route)
            candidate_used = sum(1 for route in candidate.routes if route)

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

            reward = 0.0
            if improved_best_feasible:
                reward = 8.0
            elif candidate_is_feasible and candidate_cost < old_cost:
                reward = 5.0
            elif candidate_cost < old_cost:
                reward = 3.0
            elif accepted:
                reward = 1.0

            self.action_weights[action_idx] = (1 - self.rho) * self.action_weights[action_idx] + self.rho * reward

            temperature *= config.ALNS_ADA_CONFIG["cooling_rate"]

            if iteration - best_iter >= config.ALNS_ADA_CONFIG["restart_stagnation"] and elite_pool:
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    temperature = max(temperature, config.ALNS_ADA_CONFIG["restart_temperature_floor"])
                    best_iter = iteration

            if iteration > 0 and iteration % 500 == 0:
                self.neighbor_graph *= 0.995

            last_history_row = {
                "iteration": iteration,
                "time_elapsed": time.perf_counter() - t0,
                "cost": candidate_cost if candidate_is_feasible else float("inf"),
                "best_cost": best_feasible_cost,
                "old_cost": old_cost,
                "candidate_cost": candidate_cost,
                "best_before": prev_best_feasible_cost,
                "best_after": best_feasible_cost,
                "action": action_name,
                "destroy": destroy_op.__name__,
                "repair": repair_op.__name__,
                "strength": strength,
                "q": q,
                "accepted": accepted,
                "candidate_feasible": candidate_is_feasible,
                "improved_best": improved_best_feasible,
                "reward": reward,
                "old_used_vessels": old_used,
                "candidate_used_vessels": candidate_used,
                "vessel_delta": old_used - candidate_used,
                "vessel_drop": candidate_used < old_used,
                "delta_cost": old_cost - candidate_cost if candidate_is_feasible else float("-inf"),
                "best_delta": (
                    prev_best_feasible_cost - best_feasible_cost
                    if improved_best_feasible and math.isfinite(prev_best_feasible_cost)
                    else 0.0
                ),
                "action_weight": self.action_weights[action_idx],
            }
            completed_iterations = iteration + 1
            delta_cost = old_cost - candidate_cost if candidate_is_feasible else 0.0
            best_delta = (
                prev_best_feasible_cost - best_feasible_cost
                if improved_best_feasible and math.isfinite(prev_best_feasible_cost)
                else 0.0
            )
            self._record_operator_event(
                operator_stats,
                action_name=action_name,
                destroy_name=destroy_op.__name__,
                repair_name=repair_op.__name__,
                phase=self._phase_bin(iteration, iterations),
                mode="roulette",
                accepted=accepted,
                candidate_feasible=candidate_is_feasible,
                improved_current=candidate_is_feasible and candidate_cost < old_cost,
                improved_best=improved_best_feasible,
                vessel_drop=candidate_used < old_used,
                reward=reward,
                delta_cost=delta_cost,
                best_delta=best_delta,
            )
            self._append_sparse_history(
                cost_history,
                last_history_row,
                improved_best=improved_best_feasible,
                force=(iteration == 0 or iteration == iterations - 1),
            )

            if ((iteration + 1) % log_every == 0) or (iteration == iterations - 1):
                current_feasible = solution_is_feasible(solution.routes, self.dataset)
                used_vessels = sum(1 for route in solution.routes if route)
                best_txt = f"{best_feasible_cost:.2f}" if best_feasible_solution is not None else "inf"
                print(
                    f"    [ALNS-Ada] iter {iteration + 1}/{iterations} | "
                    f"curr={solution.cost:.2f} | best={best_txt} | "
                    f"feasible={current_feasible} | used={used_vessels}"
                )

        exec_time = time.perf_counter() - t0
        self._ensure_final_history(cost_history, last_history_row)
        run_metadata = {
            "time_limit_seconds": time_limit_seconds,
            "completed_iterations": completed_iterations,
            "stopping_reason": stopping_reason,
        }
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
                "operator_stats": self._operator_stats_rows(operator_stats),
                **run_metadata,
            }

        return {
            "initial_solution": initial_solution,
            "initial_cost": initial_cost,
            "final_solution": best_feasible_solution,
            "final_cost": best_feasible_cost,
            "final_routes": best_feasible_solution.routes,
            "execution_time": exec_time,
            "cost_history": cost_history,
            "operator_stats": self._operator_stats_rows(operator_stats),
            **run_metadata,
        }


__all__ = ["ALNS_ada"]


