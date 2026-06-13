"""Classic ALNS variant with random operator selection."""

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
from src.operators.destroy import update_neighbor_graph
from .evaluation import evaluate_solution
from .rl.operator_selection import curated_actions, route_edges


class ALNS(BaseALNS):
    """Baseline ALNS with uniformly random operator selection."""

    def __init__(self, dataset: Any):
        super().__init__(dataset=dataset, elite_size=config.ALNS_BASE_CONFIG["elite_size"])
        self.actions = curated_actions()
        self.destroy_ops = [a[1] for a in self.actions]
        self.repair_ops = [a[2] for a in self.actions]
        self.destroy_strength = config.ALNS_DESTROY_STRENGTHS

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def apply_destroy(self, destroy_op, solution, best_cost=float("inf"), q=None):
        name = destroy_op.__name__
        if name == "weak_route_removal":
            return destroy_op(solution, self.dataset)
        if name == "route_removal":
            return destroy_op(solution)
        if name == "neighbor_graph_removal":
            return destroy_op(solution, self.dataset, self.neighbor_graph, q, best_cost)
        if name == "shaw_removal":
            return destroy_op(solution, self.dataset, q, self.relatedness_matrix)
        if name in {"worst_removal", "fuel_marginal_removal"}:
            return destroy_op(solution, self.dataset, evaluate_solution, q)
        if name == "random_removal":
            return destroy_op(solution, q)
        return destroy_op(solution, self.dataset, q)

    def solve(self, iterations=None, **kwargs):
        if iterations is None:
            iterations = config.ALNS_BASE_CONFIG["iterations"]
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
        temperature = config.ALNS_BASE_CONFIG["initial_temperature"]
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
            action_name, destroy_op, repair_op = random.choice(self.actions)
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

            removed = self.apply_destroy(
                destroy_op,
                candidate,
                best_cost=best_feasible_cost,
                q=q,
            )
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
                if candidate_cost < best_feasible_cost:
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

            temperature *= config.ALNS_BASE_CONFIG["cooling_rate"]

            if iteration - best_iter >= config.ALNS_BASE_CONFIG["restart_stagnation"] and elite_pool:
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    temperature = max(temperature, config.ALNS_BASE_CONFIG["restart_temperature_floor"])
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
                "old_used_vessels": old_used,
                "candidate_used_vessels": candidate_used,
                "vessel_delta": old_used - candidate_used,
                "vessel_drop": candidate_used < old_used,
                "delta_cost": old_cost - candidate_cost if candidate_is_feasible else float("-inf"),
                "best_delta": prev_best_feasible_cost - best_feasible_cost if improved_best_feasible and math.isfinite(prev_best_feasible_cost) else 0.0,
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
                mode="random",
                accepted=accepted,
                candidate_feasible=candidate_is_feasible,
                improved_current=candidate_is_feasible and candidate_cost < old_cost,
                improved_best=improved_best_feasible,
                vessel_drop=candidate_used < old_used,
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
                    f"    [ALNS] iter {iteration + 1}/{iterations} | "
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


__all__ = ["ALNS"]


