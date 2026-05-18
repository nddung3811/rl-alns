"""Research-oriented RL hyper-heuristics for ALNS.

This module provides two compact RL variants designed for stable comparison:
- ALNS_RL_Family: family-level RL over (mode, q_level), 9 actions.
- ALNS_RL_Direct: direct RL over operator+scale actions, 7 actions.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from copy import deepcopy
from typing import Any

import config
import numpy as np

from src.utils.fitness import solution_is_feasible
from src.utils.initialization import construct_initial_solution

from ..base_alns import BaseALNS
from src.operators.destroy import (
    neighbor_graph_removal,
    random_removal,
    shaw_removal,
    temporal_outlier_removal,
    distance_cluster_removal,
    update_neighbor_graph,
    worst_removal,
)
from ..evaluation import evaluate_solution
from src.operators.repair import regret_insert, smart_regret_insert, temporal_corridor_regret


def _route_map(routes: list[list[int]]) -> dict[int, int]:
    mapping = {}
    for ri, route in enumerate(routes):
        for node in route:
            mapping[node] = ri
    return mapping


def _route_change_ratio(old_routes: list[list[int]], new_routes: list[list[int]]) -> float:
    old_map = _route_map(old_routes)
    new_map = _route_map(new_routes)
    if not old_map:
        return 0.0
    changed = sum(
        1 for node, old_ri in old_map.items()
        if node in new_map and new_map[node] != old_ri
    )
    return changed / max(1, len(old_map))


def _edge_set(routes: list[list[int]]) -> set[tuple[Any, Any]]:
    edges = set()
    for route in routes:
        if not route:
            continue
        edges.add(("depot", route[0]))
        for i in range(len(route) - 1):
            edges.add((route[i], route[i + 1]))
        edges.add((route[-1], "depot"))
    return edges


def _edge_novelty_vs_archive(routes: list[list[int]], elite_pool: list[dict[str, Any]]) -> float:
    """Novelty in [0,1], where 1 means low overlap with elite archive."""
    current_edges = _edge_set(routes)
    if not current_edges or not elite_pool:
        return 1.0

    max_overlap = 0.0
    for item in elite_pool:
        elite_edges = _edge_set(item["solution"].routes)
        if not elite_edges:
            continue
        overlap = len(current_edges & elite_edges) / max(1, len(current_edges))
        max_overlap = max(max_overlap, overlap)
    return 1.0 - max_overlap


def _temporal_pressure(solution: Any, dataset: Any) -> float:
    waits = 0.0
    min_slack = math.inf
    n_nodes = 0

    for route_idx, route in enumerate(solution.routes):
        if not route:
            continue
        fleet = dataset.fleets[min(route_idx, len(dataset.fleets) - 1)]
        speed = max(fleet["speed_kmh"], 1e-9)
        t = 0.0
        prev = "depot"
        for node in route:
            if prev == "depot":
                dist = dataset.dist_depot_to_point(node)
            else:
                dist = dataset.dist_point_to_point(prev, node)
            arrival = t + dist / speed
            tw_start = dataset.tw_start[node]
            tw_end = dataset.tw_end[node]
            wait = max(0.0, tw_start - arrival)
            effective = max(arrival, tw_start)
            slack = max(0.0, tw_end - effective)
            waits += wait
            min_slack = min(min_slack, slack)
            t = effective + dataset.service_times[node]
            prev = node
            n_nodes += 1

    if min_slack is math.inf:
        min_slack = 0.0
    wait_per_node = waits / max(1, n_nodes)
    return wait_per_node + (1.0 / (0.5 + min_slack))


class _TabularQ:
    def __init__(self, n_states: int, n_actions: int, alpha: float, gamma: float) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.Q = np.zeros((n_states, n_actions), dtype=float)

    def update(self, state: int, action: int, reward: float, next_state: int) -> float:
        old_q = self.Q[state, action]
        td_target = reward + self.gamma * np.max(self.Q[next_state])
        td_error = td_target - old_q
        self.Q[state, action] = old_q + self.alpha * td_error
        return float(td_error)


class _RLCore(BaseALNS):
    """Shared RL helpers for the two research variants."""

    n_states = 54

    def __init__(self, dataset: Any) -> None:
        super().__init__(dataset=dataset, elite_size=config.ALNS_Q_CONFIG.get("elite_size", 5))
        self.n_step = 5
        self.gamma = 0.90
        self.initial_temperature = config.ALNS_Q_CONFIG.get("initial_temperature", 1000.0)
        self.cooling_rate = config.ALNS_Q_CONFIG.get("cooling_rate", 0.999)
        self.restart_stagnation = config.ALNS_Q_CONFIG.get("restart_stagnation", 2000)
        self.restart_temperature_floor = config.ALNS_Q_CONFIG.get("restart_temperature_floor", 100.0)

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    @staticmethod
    def _stagnation_state(stagnation_steps: int) -> int:
        if stagnation_steps <= 40:
            return 0
        if stagnation_steps <= 140:
            return 1
        return 2

    @staticmethod
    def _diversity_state(novelty: float) -> int:
        if novelty < 0.20:
            return 0
        if novelty < 0.45:
            return 1
        return 2

    @staticmethod
    def _temporal_state(pressure: float) -> int:
        if pressure < 0.65:
            return 0
        if pressure < 1.45:
            return 1
        return 2

    @staticmethod
    def _feasibility_state(accepted_ratio_recent: float) -> int:
        return 1 if accepted_ratio_recent >= 0.35 else 0

    def _encode_state(
        self,
        stagnation_steps: int,
        novelty: float,
        pressure: float,
        accepted_ratio_recent: float,
    ) -> int:
        s = self._stagnation_state(stagnation_steps)
        d = self._diversity_state(novelty)
        t = self._temporal_state(pressure)
        f = self._feasibility_state(accepted_ratio_recent)
        return ((s * 3 + d) * 3 + t) * 2 + f

    @staticmethod
    def _q_from_level(level: str, n_nodes: int) -> int:
        if n_nodes <= 0:
            return 0
        if level == "small":
            lo = max(1, int(0.05 * n_nodes))
            hi = max(lo, int(0.10 * n_nodes))
        elif level == "medium":
            lo = max(2, int(0.10 * n_nodes))
            hi = max(lo, int(0.18 * n_nodes))
        else:  # large
            lo = max(3, int(0.18 * n_nodes))
            hi = max(lo, int(0.30 * n_nodes))
        return min(n_nodes, random.randint(lo, hi))

    def _apply_destroy(self, op_name: str, solution: Any, q: int, best_cost: float) -> list[int]:
        if q <= 0:
            return []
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
        if op_name == "distance_cluster":
            return distance_cluster_removal(solution, self.dataset, q)
        raise ValueError(f"Unknown destroy operator: {op_name}")

    def _reward(
        self,
        old_cost: float,
        candidate_cost: float,
        accepted: bool,
        candidate_feasible: bool,
        improved_best: bool,
        novelty: float,
        route_change_ratio: float,
    ) -> float:
        if not candidate_feasible:
            return -1.6

        improvement = max(0.0, (old_cost - candidate_cost) / max(old_cost, 1e-9))
        accepted_bonus = 0.25 if accepted else -0.10
        novelty_score = 0.7 * novelty + 0.3 * route_change_ratio
        reward = 8.0 * improvement + accepted_bonus + 0.9 * novelty_score
        if improved_best:
            reward += 2.0
        return float(reward)

    def _accept_candidate(
        self,
        current_solution: Any,
        candidate: Any,
        temperature: float,
        current_feasible: bool,
        candidate_feasible: bool,
    ) -> bool:
        if candidate_feasible and not current_feasible:
            return True
        if current_feasible and not candidate_feasible:
            return False
        return self.accept(candidate.cost, current_solution.cost, max(temperature, 1e-9))

    def _update_n_step(
        self,
        q_model: _TabularQ,
        traj: deque[dict[str, Any]],
        next_state: int,
    ) -> None:
        if len(traj) < self.n_step:
            return
        rewards = [traj[i]["reward"] for i in range(self.n_step)]
        g = 0.0
        for i, r in enumerate(rewards):
            g += (self.gamma ** i) * r
        first = traj.popleft()
        q_model.update(first["state"], first["action"], g, next_state)

    def _flush_n_step(self, q_model: _TabularQ, traj: deque[dict[str, Any]], terminal_state: int) -> None:
        while traj:
            g = 0.0
            for i, row in enumerate(traj):
                g += (self.gamma ** i) * row["reward"]
            first = traj.popleft()
            q_model.update(first["state"], first["action"], g, terminal_state)

    def _finalize(self, initial_solution: Any, initial_cost: float, best_solution: Any, best_cost: float, t0: float, cost_history: list[dict[str, Any]]) -> dict[str, Any]:
        exec_time = float(max(0.0, time.time() - t0))
        if best_solution is None:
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
            "final_solution": best_solution,
            "final_cost": best_cost,
            "final_routes": best_solution.routes,
            "execution_time": exec_time,
            "cost_history": cost_history,
        }


class ALNS_RL_Family(_RLCore):
    """Family-level RL hyper-heuristic (main variant)."""

    MODES = ("local", "temporal", "large")
    Q_LEVELS = ("small", "medium", "large")

    def __init__(self, dataset: Any):
        super().__init__(dataset)
        self.actions = [(m, q) for m in self.MODES for q in self.Q_LEVELS]  # 9 actions
        self.q_model = _TabularQ(n_states=self.n_states, n_actions=len(self.actions), alpha=0.12, gamma=self.gamma)
        self.family_ops = {
            "local": ["shaw", "neighbor_graph", "worst"],
            "temporal": ["temporal_outlier", "shaw", "neighbor_graph"],
            "large": ["worst", "distance_cluster", "random"],
        }
        self.op_weights = {
            mode: {op: 1.0 for op in ops}
            for mode, ops in self.family_ops.items()
        }
        self.rho = 0.12

    def _epsilon(self, state: int) -> float:
        stagnation_state = state // 18
        if stagnation_state == 0:
            return 0.10
        if stagnation_state == 1:
            return 0.20
        return 0.35

    def _select_action(self, state: int) -> int:
        eps = self._epsilon(state)
        if random.random() < eps:
            return random.randrange(len(self.actions))
        row = self.q_model.Q[state]
        best = np.flatnonzero(row == np.max(row))
        return int(np.random.choice(best))

    @staticmethod
    def _weighted_choice(items: list[str], weights: list[float]) -> str:
        total = sum(weights)
        if total <= 0:
            return random.choice(items)
        threshold = random.uniform(0.0, total)
        acc = 0.0
        for item, w in zip(items, weights):
            acc += w
            if acc >= threshold:
                return item
        return items[-1]

    def _sample_operator(self, mode: str) -> str:
        ops = self.family_ops[mode]
        weights = [self.op_weights[mode][op] for op in ops]
        return self._weighted_choice(ops, weights)

    def _update_operator_weight(self, mode: str, op: str, reward: float) -> None:
        # Recency decay toward neutral weight 1.0
        for name in self.op_weights[mode]:
            self.op_weights[mode][name] = 0.995 * self.op_weights[mode][name] + 0.005 * 1.0
        signal = max(0.10, 1.0 + 0.35 * reward)
        self.op_weights[mode][op] = (1 - self.rho) * self.op_weights[mode][op] + self.rho * signal

    def solve(self, iterations: int | None = None, **kwargs: Any) -> dict[str, Any]:
        if iterations is None:
            iterations = config.ALNS_Q_CONFIG.get("iterations", 25000)

        t0 = time.time()
        solution = self.initial_solution()
        initial_solution = solution.copy()
        initial_cost = solution.cost

        best_solution = None
        best_cost = float("inf")
        best_iter = 0
        elite_pool: list[dict[str, Any]] = []
        accepted_recent: deque[int] = deque(maxlen=20)
        cost_history: list[dict[str, Any]] = []
        traj: deque[dict[str, Any]] = deque()

        if solution_is_feasible(solution.routes, self.dataset):
            best_solution = deepcopy(solution)
            best_cost = solution.cost
            self._store_elite(elite_pool, solution)
        current_feasible = solution_is_feasible(solution.routes, self.dataset)

        temperature = self.initial_temperature
        novelty = _edge_novelty_vs_archive(solution.routes, elite_pool)
        pressure = _temporal_pressure(solution, self.dataset)
        accepted_ratio = 1.0
        state = self._encode_state(0, novelty, pressure, accepted_ratio)

        log_every = max(1, int(getattr(config, "RL_PROGRESS_LOG_EVERY", 500)))
        for it in range(iterations):
            if ((it + 1) % log_every == 0) or (it == iterations - 1):
                used_vessels = sum(1 for route in solution.routes if route)
                best_txt = f"{best_cost:.2f}" if best_solution is not None else "inf"
                print(
                    f"    [ALNS-RL-Family] iter {it + 1}/{iterations} | "
                    f"curr={solution.cost:.2f} | best={best_txt} | "
                    f"feasible={current_feasible} | used={used_vessels}"
                )
            old_cost = solution.cost
            old_routes = [r[:] for r in solution.routes]
            stagnation = it - best_iter

            action_id = self._select_action(state)
            mode, q_level = self.actions[action_id]
            op_name = self._sample_operator(mode)

            candidate = solution.copy()
            n_nodes = len(candidate.all_nodes())
            q = self._q_from_level(q_level, n_nodes)

            removed = self._apply_destroy(op_name, candidate, q, best_cost)
            self._prepare_repair_context(solution, candidate, removed, op_name)
            if mode == "local":
                candidate = smart_regret_insert(candidate, self.dataset, evaluate_solution, removed)
            elif mode == "temporal":
                candidate = temporal_corridor_regret(candidate, self.dataset, evaluate_solution, removed)
            else:
                candidate = regret_insert(candidate, self.dataset, evaluate_solution, removed)
            evaluate_solution(candidate, self.dataset)

            candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)
            improved_best = False
            if candidate_feasible:
                self._store_elite(elite_pool, candidate)
                if candidate.cost < best_cost:
                    best_solution = deepcopy(candidate)
                    best_cost = candidate.cost
                    best_iter = it
                    improved_best = True

            accepted = self._accept_candidate(
                solution,
                candidate,
                temperature,
                current_feasible=current_feasible,
                candidate_feasible=candidate_feasible,
            )
            if accepted:
                solution = candidate
                current_feasible = candidate_feasible
            accepted_recent.append(1 if accepted else 0)

            if accepted and candidate_feasible and candidate.cost <= 1.05 * best_cost:
                update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

            route_change = _route_change_ratio(old_routes, candidate.routes)
            novelty = _edge_novelty_vs_archive(candidate.routes, elite_pool)
            reward = self._reward(
                old_cost=old_cost,
                candidate_cost=candidate.cost,
                accepted=accepted,
                candidate_feasible=candidate_feasible,
                improved_best=improved_best,
                novelty=novelty,
                route_change_ratio=route_change,
            )
            self._update_operator_weight(mode, op_name, reward)

            accepted_ratio = sum(accepted_recent) / max(1, len(accepted_recent))
            pressure = _temporal_pressure(solution if accepted else candidate, self.dataset)
            next_state = self._encode_state(stagnation, novelty, pressure, accepted_ratio)

            traj.append({"state": state, "action": action_id, "reward": reward})
            self._update_n_step(self.q_model, traj, next_state)

            state = next_state
            temperature *= self.cooling_rate

            if it - best_iter >= self.restart_stagnation and elite_pool:
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    best_iter = it
                    temperature = max(temperature, self.restart_temperature_floor)

            cost_history.append({
                "iteration": it,
                "cost": candidate.cost if candidate_feasible else float("inf"),
                "best_cost": best_cost,
                "destroy": op_name,
                "repair": "family_mode",
                "mode": mode,
                "q_level": q_level,
                "q": q,
                "accepted": accepted,
                "candidate_feasible": candidate_feasible,
                "improved_best": improved_best,
                "reward": reward,
                "novelty": novelty,
                "route_change_ratio": route_change,
            })

        self._flush_n_step(self.q_model, traj, state)
        return self._finalize(initial_solution, initial_cost, best_solution, best_cost, t0, cost_history)


class ALNS_RL_Direct(_RLCore):
    """Direct operator RL baseline with softmax exploration."""

    def __init__(self, dataset: Any):
        super().__init__(dataset)
        self.actions = [
            ("shaw", "small"),
            ("shaw", "large"),
            ("worst", "medium"),
            ("neighbor_graph", "medium"),
            ("temporal_outlier", "medium"),
            ("distance_cluster", "large"),
            ("random", "small"),
        ]
        self.q_model = _TabularQ(n_states=self.n_states, n_actions=len(self.actions), alpha=0.10, gamma=self.gamma)
        self.tau_start = 1.35
        self.tau_end = 0.45

    def _tau(self, it: int, total: int) -> float:
        frac = min(1.0, max(0.0, it / max(1, total - 1)))
        return self.tau_start * ((self.tau_end / self.tau_start) ** frac)

    def _select_action(self, state: int, tau: float, recent_actions: deque[int]) -> int:
        # Anti-collapse: if one action dominates recent usage, push exploration.
        if len(recent_actions) >= 40:
            counts = {}
            for a in recent_actions:
                counts[a] = counts.get(a, 0) + 1
            dominant_ratio = max(counts.values()) / len(recent_actions)
            if dominant_ratio > 0.70:
                tau *= 1.35
                if random.random() < 0.25:
                    least_used = min(range(len(self.actions)), key=lambda a: counts.get(a, 0))
                    return least_used

        q_row = self.q_model.Q[state]
        shifted = q_row - np.max(q_row)
        probs = np.exp(shifted / max(1e-6, tau))
        probs = probs / np.sum(probs)
        return int(np.random.choice(len(self.actions), p=probs))

    def solve(self, iterations: int | None = None, **kwargs: Any) -> dict[str, Any]:
        if iterations is None:
            iterations = config.ALNS_Q_CONFIG.get("iterations", 25000)

        t0 = time.time()
        solution = self.initial_solution()
        initial_solution = solution.copy()
        initial_cost = solution.cost

        best_solution = None
        best_cost = float("inf")
        best_iter = 0
        elite_pool: list[dict[str, Any]] = []
        accepted_recent: deque[int] = deque(maxlen=20)
        recent_actions: deque[int] = deque(maxlen=60)
        cost_history: list[dict[str, Any]] = []
        traj: deque[dict[str, Any]] = deque()

        if solution_is_feasible(solution.routes, self.dataset):
            best_solution = deepcopy(solution)
            best_cost = solution.cost
            self._store_elite(elite_pool, solution)
        current_feasible = solution_is_feasible(solution.routes, self.dataset)

        temperature = self.initial_temperature
        novelty = _edge_novelty_vs_archive(solution.routes, elite_pool)
        pressure = _temporal_pressure(solution, self.dataset)
        accepted_ratio = 1.0
        state = self._encode_state(0, novelty, pressure, accepted_ratio)

        log_every = max(1, int(getattr(config, "RL_PROGRESS_LOG_EVERY", 500)))
        for it in range(iterations):
            if ((it + 1) % log_every == 0) or (it == iterations - 1):
                used_vessels = sum(1 for route in solution.routes if route)
                best_txt = f"{best_cost:.2f}" if best_solution is not None else "inf"
                print(
                    f"    [ALNS-RL-Direct] iter {it + 1}/{iterations} | "
                    f"curr={solution.cost:.2f} | best={best_txt} | "
                    f"feasible={current_feasible} | used={used_vessels}"
                )
            old_cost = solution.cost
            old_routes = [r[:] for r in solution.routes]
            stagnation = it - best_iter

            tau = self._tau(it, iterations)
            action_id = self._select_action(state, tau, recent_actions)
            op_name, q_level = self.actions[action_id]
            recent_actions.append(action_id)

            candidate = solution.copy()
            n_nodes = len(candidate.all_nodes())
            q = self._q_from_level(q_level, n_nodes)

            removed = self._apply_destroy(op_name, candidate, q, best_cost)
            self._prepare_repair_context(solution, candidate, removed, op_name)
            if op_name == "temporal_outlier":
                candidate = temporal_corridor_regret(candidate, self.dataset, evaluate_solution, removed)
            else:
                candidate = regret_insert(candidate, self.dataset, evaluate_solution, removed)
            evaluate_solution(candidate, self.dataset)

            candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)
            improved_best = False
            if candidate_feasible:
                self._store_elite(elite_pool, candidate)
                if candidate.cost < best_cost:
                    best_solution = deepcopy(candidate)
                    best_cost = candidate.cost
                    best_iter = it
                    improved_best = True

            accepted = self._accept_candidate(
                solution,
                candidate,
                temperature,
                current_feasible=current_feasible,
                candidate_feasible=candidate_feasible,
            )
            if accepted:
                solution = candidate
                current_feasible = candidate_feasible
            accepted_recent.append(1 if accepted else 0)

            if accepted and candidate_feasible and candidate.cost <= 1.05 * best_cost:
                update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

            route_change = _route_change_ratio(old_routes, candidate.routes)
            novelty = _edge_novelty_vs_archive(candidate.routes, elite_pool)
            reward = self._reward(
                old_cost=old_cost,
                candidate_cost=candidate.cost,
                accepted=accepted,
                candidate_feasible=candidate_feasible,
                improved_best=improved_best,
                novelty=novelty,
                route_change_ratio=route_change,
            )

            accepted_ratio = sum(accepted_recent) / max(1, len(accepted_recent))
            pressure = _temporal_pressure(solution if accepted else candidate, self.dataset)
            next_state = self._encode_state(stagnation, novelty, pressure, accepted_ratio)

            traj.append({"state": state, "action": action_id, "reward": reward})
            self._update_n_step(self.q_model, traj, next_state)

            state = next_state
            temperature *= self.cooling_rate

            if it - best_iter >= self.restart_stagnation and elite_pool:
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    best_iter = it
                    temperature = max(temperature, self.restart_temperature_floor)

            cost_history.append({
                "iteration": it,
                "cost": candidate.cost if candidate_feasible else float("inf"),
                "best_cost": best_cost,
                "destroy": op_name,
                "repair": "direct_rl",
                "q_level": q_level,
                "q": q,
                "tau": tau,
                "accepted": accepted,
                "candidate_feasible": candidate_feasible,
                "improved_best": improved_best,
                "reward": reward,
                "novelty": novelty,
                "route_change_ratio": route_change,
            })

        self._flush_n_step(self.q_model, traj, state)
        return self._finalize(initial_solution, initial_cost, best_solution, best_cost, t0, cost_history)


__all__ = ["ALNS_RL_Family", "ALNS_RL_Direct"]
