from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

import config
from src.utils.fitness import route_constraint_report, solution_is_feasible
from src.utils.initialization import construct_initial_solution

from ..base_alns import BaseALNS
from src.operators.destroy import update_neighbor_graph
from ..evaluation import evaluate_solution
from .operator_utils import compute_state, curated_actions, edge_diversity, route_edges
from .operator_utils import neighbor_action_ids, scheduled_neighbor_enabled, state_components


@dataclass(frozen=True)
class OnlineQConfig:
    episodes: int = 1
    steps_per_episode: int = 400
    warmup_fraction: float = 0.10
    alpha: float = 0.10
    gamma: float = 0.20
    softmax_tau: float = 1.2
    softmax_tau_min: float = 0.5
    softmax_tau_decay: float = 0.9995
    q_init: float = 0.0
    q_noise: float = 1e-3
    initial_temperature: float = 1000.0
    cooling_rate: float = 0.9990
    restart_temperature_floor: float = 100.0
    elite_size: int = 5


class OnlineQLearningSelector:
    def __init__(self, n_states=12, n_actions=20, alpha=0.10, gamma=0.20, softmax_tau=1.2, softmax_tau_min=0.5, softmax_tau_decay=0.9995, q_init=0.0, q_noise=1e-3, **kwargs):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.softmax_tau = softmax_tau
        self.softmax_tau_min = softmax_tau_min
        self.softmax_tau_max = float(kwargs.get("softmax_tau_max", 1.8))
        self.softmax_tau_decay = softmax_tau_decay
        self.q_init = q_init
        self.q_noise = q_noise
        self.reset()

    def reset(self):
        noise = np.random.uniform(-self.q_noise, self.q_noise, size=(self.n_states, self.n_actions))
        self.Q = np.full((self.n_states, self.n_actions), self.q_init, dtype=float) + noise

    def save(self, path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        np.savez(path, Q=self.Q, tau=np.array([self.softmax_tau], dtype=float))

    def load(self, path):
        if not os.path.exists(path):
            return False
        data = np.load(path)
        if "Q" in data and data["Q"].shape == self.Q.shape:
            self.Q = data["Q"].copy()
            if "tau" in data:
                self.softmax_tau = max(self.softmax_tau_min, float(np.asarray(data["tau"]).reshape(-1)[0]))
            return True
        return False

    def random_action(self, allowed_action_ids=None):
        candidates = allowed_action_ids if allowed_action_ids else list(range(self.n_actions))
        return {"action_id": random.choice(candidates), "mode": "warmup_random"}

    def select_action(self, state, allowed_action_ids=None):
        q = self.Q[state]
        mask = np.full(self.n_actions, False, dtype=bool)
        if allowed_action_ids:
            mask[np.asarray(allowed_action_ids, dtype=int)] = True
        else:
            mask[:] = True
        masked_q = np.where(mask, q, -1e9)
        exp_q = np.exp((masked_q - np.max(masked_q)) / max(1e-6, self.softmax_tau))
        p = exp_q / np.sum(exp_q)
        a = int(np.random.choice(self.n_actions, p=p))
        return {"action_id": a, "mode": "softmax", "q_value": float(self.Q[state, a])}

    def update(self, state, action_id, reward, next_state):
        best_next = float(np.max(self.Q[next_state]))
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state, action_id]
        self.Q[state, action_id] += self.alpha * td_error
        return td_error

    def decay(self):
        self.softmax_tau = max(self.softmax_tau_min, self.softmax_tau * self.softmax_tau_decay)

    def increase_tau(self, factor=1.02):
        self.softmax_tau = min(self.softmax_tau_max, self.softmax_tau * factor)


class ALNS_RL_OnlinePaperQ(BaseALNS):
    n_states = 12
    online_evaluation = True
    destroy_strength = [1.0]
    selector_class = OnlineQLearningSelector

    def __init__(self, dataset: Any, selector: OnlineQLearningSelector | None = None, q_config: OnlineQConfig | None = None, episode: int = 1, **kwargs: Any) -> None:
        self.q_config = q_config or OnlineQConfig()
        super().__init__(dataset=dataset, elite_size=self.q_config.elite_size)
        self.actions = curated_actions()
        self.n_actions = len(self.actions)
        self._neighbor_action_ids = set(neighbor_action_ids(self.actions))
        # Compatibility with training service bootstrap.
        self.destroy_ops = [a[1] for a in self.actions]
        self.repair_ops = [a[2] for a in self.actions]
        self.selector = selector or OnlineQLearningSelector(
            n_states=self.n_states,
            n_actions=self.n_actions,
            alpha=self.q_config.alpha,
            gamma=self.q_config.gamma,
            softmax_tau=self.q_config.softmax_tau,
            softmax_tau_min=self.q_config.softmax_tau_min,
            softmax_tau_decay=self.q_config.softmax_tau_decay,
            q_init=self.q_config.q_init,
            q_noise=self.q_config.q_noise,
        )
        self.action_id_by_name = {name: idx for idx, (name, _, _) in enumerate(self.actions)}
        self.action_pools = self._build_action_pools()

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def _choose_destroy_q(self, state, mode):
        n = len(self.dataset.debris_indices)
        base_q = int(round(0.16 * n))
        s_bin, c_bin, p_bin = state_components(state)
        if s_bin == 0:
            base_q -= 1
        elif s_bin == 2:
            base_q += 1
        if c_bin == 1:
            base_q += 1
        if p_bin == 1:
            base_q -= 1
        if mode == "refine":
            base_q -= 1
        elif mode == "escape":
            base_q += 1
        q_min = max(4, getattr(config, "DESTROY_Q_MIN_ABS", 5))
        q_max = min(n, max(q_min, getattr(config, "DESTROY_Q_MAX_ABS", 9)))
        return max(q_min, min(q_max, base_q))

    def _build_action_pools(self):
        consolidate_names = [
            "load_balanced+regret2",
            "load_balanced+temporal_corridor",
            "load_balanced+struct_regret3",
            "route+regret2",
            "route+temporal_corridor",
            "route+struct_regret3",
            "shaw+regret2",
            "shaw+struct_regret3",
            "shaw+temporal_corridor",
        ]
        refine_names = [
            "neighbor_graph+regret2",
            "shaw+regret2",
            "route+regret2",
            "bad_edge+regret2",
            "tw_conflict+regret2",
            "boundary+regret2",
            "neighbor_graph+struct_regret3",
            "route+temporal_corridor",
            "load_balanced+regret2",
            "shaw+temporal_corridor",
        ]
        escape_names = [
            "random+regret2",
            "random+temporal_corridor",
            "boundary+temporal_corridor",
            "tw_conflict+temporal_corridor",
            "route+fuel_regret",
            "neighbor_graph+struct_regret3",
            "bad_edge+struct_regret3",
            "route+struct_regret3",
        ]
        def ids(names):
            return [self.action_id_by_name[n] for n in names if n in self.action_id_by_name]
        return {
            "consolidate": ids(consolidate_names),
            "refine": ids(refine_names),
            "escape": ids(escape_names),
        }

    def _search_mode(self, state, stagnation, no_drop_streak):
        s_bin, c_bin, _ = state_components(state)
        no_drop_limit = int(config.ALNS_Q_CONFIG.get("no_drop_refine_steps", 1200))
        deep_stag = stagnation >= int(config.ALNS_Q_CONFIG.get("stagnation_bins", (400, 2500))[1])
        if deep_stag and no_drop_streak >= no_drop_limit // 2:
            return "escape"
        # Neu state van cho thay co kha nang dong bot tau thi uu tien consolidate,
        # tranh bi khoa vinh vien trong refine khi no_drop_streak tang som.
        if c_bin == 1 and s_bin <= 1:
            return "consolidate"
        if s_bin == 2 and no_drop_streak >= no_drop_limit:
            return "escape"
        return "refine"

    def _targeted_route_removal(self, candidate):
        best_idx = None
        best_score = float("inf")
        for route_idx, route in enumerate(candidate.routes):
            if not route:
                continue
            fleet = self.dataset.fleets[min(route_idx, len(self.dataset.fleets) - 1)]
            cap = max(1e-9, fleet["capacity_tons"])
            load = sum(self.dataset.weights[node] for node in route)
            load_ratio = load / cap
            # score thap hon => route nho va tai thap, uu tien dong route nay
            score = 0.7 * load_ratio + 0.3 * (len(route) / max(1, len(self.dataset.debris_indices)))
            if score < best_score:
                best_score = score
                best_idx = route_idx
        if best_idx is None:
            return []
        removed = candidate.routes[best_idx][:]
        candidate.routes[best_idx] = []
        return removed

    def _apply_destroy(self, destroy_op, candidate, q, best_feasible_cost, prioritize_consolidation=False):
        name = destroy_op.__name__
        if name == "route_removal":
            if prioritize_consolidation:
                return self._targeted_route_removal(candidate)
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

    def _route_signature(self, routes):
        return tuple(tuple(route) for route in routes if route)

    def _allowed_action_ids(self, state, mode, iteration, total_iterations):
        pool = self.action_pools.get(mode, list(range(self.n_actions)))
        allowed = list(pool) if pool else list(range(self.n_actions))
        s_bin, c_bin, p_bin = state_components(state)
        if not scheduled_neighbor_enabled(iteration, total_iterations):
            allowed = [idx for idx in allowed if idx not in self._neighbor_action_ids]
        # soft-gating: khi co kha nang dong bot tau va ap luc ranh buoc chua cao,
        # tranh pha tw_conflict de uu tien compact route.
        if mode == "consolidate" and c_bin == 1 and p_bin == 0 and s_bin <= 1:
            filtered = []
            for idx in allowed:
                _, destroy_op, _ = self.actions[idx]
                if destroy_op.__name__ == "time_window_conflict_removal":
                    continue
                filtered.append(idx)
            if filtered:
                allowed = filtered
        if mode == "refine":
            # refine mode: han che random de tranh pha search.
            filtered = []
            for idx in allowed:
                _, destroy_op, _ = self.actions[idx]
                if destroy_op.__name__ == "random_removal":
                    continue
                filtered.append(idx)
            if filtered:
                allowed = filtered
        return allowed if allowed else list(range(self.n_actions))

    def _reward(
        self,
        old_cost,
        candidate_cost,
        accepted,
        candidate_feasible,
        improved_best,
        old_routes,
        env_routes,
        removed_count,
        stagnation_steps,
        novelty,
        repeated_signature,
        mode,
    ):
        delta = (old_cost - candidate_cost) / max(abs(old_cost), 1e-9)
        reward = float(np.clip(28.0 * delta, -2.5, 2.5))
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in env_routes if r)
        vessel_delta = old_used - new_used
        vessel_drop_reward = float(config.ALNS_Q_CONFIG.get("vessel_drop_reward", 2.8))
        vessel_increase_penalty = float(config.ALNS_Q_CONFIG.get("vessel_increase_penalty", 1.0))
        if vessel_delta > 0:
            mode_mult = 1.0 if mode == "consolidate" else 0.35
            reward += (vessel_drop_reward * mode_mult) * vessel_delta
            if candidate_feasible:
                reward += (1.0 if mode == "consolidate" else 0.2) * vessel_delta
        elif vessel_delta < 0:
            reward -= vessel_increase_penalty * abs(vessel_delta)
        if candidate_feasible and improved_best:
            reward += 8.0
        if accepted and candidate_feasible:
            reward += 0.25
        elif accepted and not candidate_feasible:
            reward -= 0.4
        else:
            reward -= 0.35
        if accepted:
            reward += 0.45 * max(0.0, novelty - 0.15)
        if accepted and repeated_signature and not improved_best:
            reward -= 0.9
        if mode == "refine" and accepted and candidate_feasible and (candidate_cost >= old_cost * 0.9999) and novelty < 0.03:
            reward -= 0.9
        if accepted and novelty < 0.05 and removed_count >= 4:
            reward -= 0.35
        if stagnation_steps >= int(config.ALNS_Q_CONFIG.get("stagnation_bins", (400, 2500))[1]) and accepted and novelty >= 0.20:
            reward += 0.35
        clip_low = float(config.ALNS_Q_CONFIG.get("reward_clip_low", -6.0))
        clip_high = float(config.ALNS_Q_CONFIG.get("reward_clip_high", 12.0))
        return float(np.clip(reward, clip_low, clip_high))

    def _soft_infeasible_metrics(self, routes):
        report = route_constraint_report(routes, self.dataset)
        total_over = 0.0
        total_cap = 0.0
        total_tw = 0.0
        for vessel in report["vessels"]:
            if vessel.get("service_points", 0) <= 0:
                continue
            cap = max(0.0, vessel["capacity"])
            load = vessel["load"]
            total_over += max(0.0, load - cap)
            total_cap += cap
            total_tw += max(0.0, vessel["time_window_violation"])
        over_ratio = (total_over / max(1e-9, total_cap)) if total_cap > 0 else 1.0
        return over_ratio, total_tw

    def _is_soft_infeasible_after_drop(self, old_routes, candidate_routes):
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in candidate_routes if r)
        if new_used >= old_used:
            return False
        over_ratio, tw_hours = self._soft_infeasible_metrics(candidate_routes)
        max_over = float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
        max_tw = float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
        return (over_ratio <= max_over) and (tw_hours <= max_tw)

    def solve(self, iterations: int | None = None, episodes: int | None = None, steps_per_episode: int | None = None, **_: Any):
        cfg = self.q_config
        if iterations is not None:
            episodes = 1
            steps_per_episode = int(iterations)
        episodes = int(episodes if episodes is not None else cfg.episodes)
        steps_per_episode = int(steps_per_episode if steps_per_episode is not None else cfg.steps_per_episode)
        total_iters = episodes * steps_per_episode
        log_every = max(1, int(getattr(config, "RL_PROGRESS_LOG_EVERY", 500)))

        self.selector.reset()
        t0 = time.time()
        solution = self.initial_solution()
        evaluate_solution(solution, self.dataset)
        initial_solution = solution.copy()
        initial_cost = solution.cost

        best_feasible_solution = solution.copy() if solution_is_feasible(solution.routes, self.dataset) else None
        best_feasible_cost = solution.cost if best_feasible_solution is not None else float("inf")
        current_feasible = best_feasible_solution is not None
        elite_pool = []
        if current_feasible:
            self._store_elite(elite_pool, solution)
        best_iter = 0
        state = compute_state(0, solution.routes, solution.routes, self.dataset)
        temperature = cfg.initial_temperature
        history = []
        action_freq = {i: 0 for i in range(self.n_actions)}
        soft_repair_steps = 0
        soft_anchor = None
        recent_signatures = []
        recent_signature_set = set()
        signature_window = int(config.ALNS_Q_CONFIG.get("signature_window", 80))
        no_drop_streak = 0

        for ep in range(episodes):
            for step in range(steps_per_episode):
                iteration = ep * steps_per_episode + step
                old_cost = solution.cost
                old_routes = [r[:] for r in solution.routes]
                old_edges = route_edges(old_routes)
                original_routes = {node: ri for ri, route in enumerate(old_routes) for node in route}
                stagnation = iteration - best_iter
                mode = self._search_mode(state, stagnation, no_drop_streak)

                allowed_actions = self._allowed_action_ids(state, mode, iteration, episodes * steps_per_episode)
                force_consolidate_try = (
                    mode == "consolidate"
                    and no_drop_streak >= int(config.ALNS_Q_CONFIG.get("force_consolidate_every", 80))
                    and (iteration % int(config.ALNS_Q_CONFIG.get("force_consolidate_period", 20)) == 0)
                )
                if force_consolidate_try:
                    forced = None
                    if "route+regret2" in self.action_id_by_name:
                        rid = self.action_id_by_name["route+regret2"]
                        if rid in allowed_actions:
                            forced = rid
                    if forced is None and "route+temporal_corridor" in self.action_id_by_name:
                        rid = self.action_id_by_name["route+temporal_corridor"]
                        if rid in allowed_actions:
                            forced = rid
                    if forced is not None:
                        sel = {"action_id": forced, "mode": "forced_consolidate"}
                    else:
                        sel = self.selector.random_action(allowed_actions)
                elif iteration < int(cfg.warmup_fraction * max(1, episodes * steps_per_episode)):
                    sel = self.selector.random_action(allowed_actions)
                else:
                    sel = self.selector.select_action(state, allowed_actions)
                action_id = sel["action_id"]
                action_freq[action_id] += 1
                action_name, destroy_op, repair_op = self.actions[action_id]

                q = self._choose_destroy_q(state, mode)
                if destroy_op.__name__ == "boundary_removal":
                    q = max(4, min(7, q))
                if destroy_op.__name__ == "load_balanced_removal":
                    q = max(3, min(6, q))
                _, c_bin, p_bin = state_components(state)
                prioritize_consolidation = (mode == "consolidate")

                candidate = solution.copy()
                removed = self._apply_destroy(
                    destroy_op,
                    candidate,
                    q,
                    best_feasible_cost,
                    prioritize_consolidation=prioritize_consolidation,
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
                    forbid_empty_route_insert=(mode == "consolidate"),
                )
                evaluate_solution(candidate, self.dataset)
                candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)
                candidate_novelty = edge_diversity(old_routes, candidate.routes)

                improved_best = False
                if candidate_feasible and candidate.cost < best_feasible_cost:
                    best_feasible_solution = candidate.copy()
                    best_feasible_cost = candidate.cost
                    best_iter = iteration
                    improved_best = True

                old_used = sum(1 for r in old_routes if r)
                new_used = sum(1 for r in candidate.routes if r)
                vessel_drop = new_used < old_used
                vessel_drop_accept_relax = float(config.ALNS_Q_CONFIG.get("vessel_drop_accept_relax", 0.04))

                if candidate_feasible and not current_feasible:
                    accepted = True
                elif current_feasible and not candidate_feasible:
                    if self._is_soft_infeasible_after_drop(old_routes, candidate.routes):
                        accepted = True
                        if soft_repair_steps == 0:
                            soft_anchor = solution.copy()
                        soft_repair_steps += 1
                    else:
                        accepted = False
                elif candidate_feasible and vessel_drop and candidate.cost <= old_cost * (1.0 + vessel_drop_accept_relax):
                    accepted = True
                elif (not current_feasible) and (not candidate_feasible) and soft_repair_steps > 0:
                    over_ratio, tw_hours = self._soft_infeasible_metrics(candidate.routes)
                    max_over = float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
                    max_tw = float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
                    if (over_ratio <= max_over) and (tw_hours <= max_tw):
                        accepted = True
                        soft_repair_steps += 1
                    else:
                        accepted = False
                else:
                    accepted = self.accept(candidate.cost, old_cost, max(temperature, 1e-9))
                if accepted and mode == "refine" and candidate_feasible and (candidate.cost >= old_cost * 0.9999) and candidate_novelty < 0.03:
                    accepted = False

                candidate_routes = [r[:] for r in candidate.routes]
                if accepted:
                    solution = candidate
                    current_feasible = candidate_feasible
                    env_routes = candidate_routes
                    route_sig = self._route_signature(env_routes)
                    repeated_signature = route_sig in recent_signature_set
                    if route_sig not in recent_signature_set:
                        recent_signatures.append(route_sig)
                        recent_signature_set.add(route_sig)
                        if len(recent_signatures) > signature_window:
                            old_sig = recent_signatures.pop(0)
                            recent_signature_set.discard(old_sig)
                    if candidate_feasible:
                        soft_repair_steps = 0
                        soft_anchor = None
                    if vessel_drop:
                        no_drop_streak = 0
                    else:
                        no_drop_streak += 1
                else:
                    env_routes = old_routes
                    repeated_signature = False
                    no_drop_streak += 1

                if candidate_feasible:
                    self._store_elite(elite_pool, candidate)
                if accepted and candidate_feasible and candidate.cost <= 1.05 * best_feasible_cost:
                    update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

                next_state = compute_state(stagnation, old_routes, env_routes, self.dataset)
                novelty = edge_diversity(old_routes, env_routes)
                reward = self._reward(
                    old_cost,
                    candidate.cost,
                    accepted,
                    candidate_feasible,
                    improved_best,
                    old_routes,
                    env_routes,
                    len(removed),
                    stagnation,
                    novelty,
                    repeated_signature,
                    mode,
                )
                td_error = self.selector.update(state, action_id, reward, next_state)
                self.selector.decay()
                if improved_best:
                    self.selector.softmax_tau = max(self.selector.softmax_tau_min, self.selector.softmax_tau * 0.97)
                elif stagnation >= int(config.ALNS_Q_CONFIG.get("stagnation_bins", (400, 2500))[1]):
                    self.selector.increase_tau(1.01)

                history.append({
                    "iteration": iteration,
                    "state": state,
                    "action_id": action_id,
                    "action_name": action_name,
                    "reward": reward,
                    "accepted": accepted,
                    "candidate_feasible": candidate_feasible,
                    "current_feasible": current_feasible,
                    "old_cost": old_cost,
                    "candidate_cost": candidate.cost,
                    "best_cost": best_feasible_cost,
                    "edge_diversity": novelty,
                    "q": q,
                    "removed_count": len(removed),
                    "td_error": td_error,
                    "mode": mode,
                })

                state = next_state
                temperature *= cfg.cooling_rate

                max_soft_steps = int(config.ALNS_Q_CONFIG.get("soft_infeasible_max_steps", 30))
                if soft_repair_steps > max_soft_steps and not current_feasible:
                    if best_feasible_solution is not None:
                        solution = best_feasible_solution.copy()
                        current_feasible = True
                    elif soft_anchor is not None:
                        solution = soft_anchor.copy()
                        current_feasible = solution_is_feasible(solution.routes, self.dataset)
                    soft_repair_steps = 0
                    soft_anchor = None
                    state = compute_state(0, solution.routes, solution.routes, self.dataset)
                    no_drop_streak = 0

                if iteration - best_iter >= config.ALNS_Q_CONFIG.get("restart_stagnation", 2000) and elite_pool:
                    restarted = self._restart_from_elite(elite_pool)
                    if restarted is not None:
                        solution = restarted
                        current_feasible = solution_is_feasible(solution.routes, self.dataset)
                        state = compute_state(0, solution.routes, solution.routes, self.dataset)
                        soft_repair_steps = 0
                        soft_anchor = None
                        no_drop_streak = 0
                    self.selector.softmax_tau = max(self.selector.softmax_tau, 0.8)
                    temperature = max(temperature, cfg.restart_temperature_floor)
                    best_iter = iteration

                if ((iteration + 1) % log_every == 0) or (iteration == total_iters - 1):
                    used_vessels = sum(1 for r in solution.routes if r)
                    best_txt = f"{best_feasible_cost:.2f}" if best_feasible_solution is not None else "inf"
                    print(
                        f"    [RL-Online] iter {iteration + 1}/{total_iters} | "
                        f"curr={solution.cost:.2f} | best={best_txt} | "
                        f"feasible={current_feasible} | used={used_vessels} | "
                        f"tau={self.selector.softmax_tau:.3f}"
                    )

        exec_time = time.time() - t0
        if best_feasible_solution is None:
            return {
                "initial_solution": initial_solution,
                "initial_cost": initial_cost,
                "final_solution": None,
                "final_cost": float("inf"),
                "final_routes": [],
                "execution_time": exec_time,
                "cost_history": history,
                "action_frequency": action_freq,
            }
        return {
            "initial_solution": initial_solution,
            "initial_cost": initial_cost,
            "final_solution": best_feasible_solution,
            "final_cost": best_feasible_cost,
            "final_routes": best_feasible_solution.routes,
            "execution_time": exec_time,
            "cost_history": history,
            "action_frequency": action_freq,
        }


ALNS_Q_OnlinePaper = ALNS_RL_OnlinePaperQ

__all__ = ["ALNS_RL_OnlinePaperQ", "ALNS_Q_OnlinePaper", "OnlineQLearningSelector", "OnlineQConfig"]
