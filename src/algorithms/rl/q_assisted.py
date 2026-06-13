from __future__ import annotations

import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

import config
from src.utils.fitness import route_constraint_report, solution_is_feasible
from src.utils.initialization import construct_initial_solution

from ..base_alns import BaseALNS
from src.operators.destroy import update_neighbor_graph
from ..evaluation import evaluate_solution
from .operator_selection import Q_ASSISTED_STATE_COUNT, compute_state, curated_actions, edge_diversity, route_edges
from .operator_selection import neighbor_action_ids, scheduled_neighbor_enabled, state_components

ROUTE_DESTROY_NAMES = {"route_removal", "weak_route_removal"}


@dataclass(frozen=True)
class QAssistedConfig:
    warmup_fraction: float = 0.10
    warmup_iterations: int = int(config.ALNS_Q_CONFIG.get("warmup_iterations", 2000))
    alpha: float = float(config.ALNS_Q_SELECTOR_CONFIG["alpha"])
    gamma: float = float(config.ALNS_Q_SELECTOR_CONFIG["gamma"])
    softmax_tau: float = float(config.ALNS_Q_SELECTOR_CONFIG["tau"])
    softmax_tau_min: float = float(config.ALNS_Q_SELECTOR_CONFIG["tau_min"])
    softmax_tau_decay: float = float(config.ALNS_Q_SELECTOR_CONFIG["tau_decay"])
    q_init: float = 0.0
    q_noise: float = 1e-3
    initial_temperature: float = float(config.ALNS_Q_CONFIG["initial_temperature"])
    cooling_rate: float = float(config.ALNS_Q_CONFIG["cooling_rate"])
    restart_temperature_floor: float = float(config.ALNS_Q_CONFIG["restart_temperature_floor"])
    elite_size: int = int(config.ALNS_Q_CONFIG["elite_size"])


class QLearningActionSelector:
    def __init__(self, n_states=12, n_actions=20, alpha=0.10, gamma=0.40, softmax_tau=0.8, softmax_tau_min=0.5, softmax_tau_decay=0.9995, q_init=0.0, q_noise=1e-3, **kwargs):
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
        data = np.load(path, allow_pickle=False)
        if not hasattr(data, "files"):
            raise ValueError("Q checkpoint must be an NPZ archive")
        with data:
            if "Q" not in data or data["Q"].shape != self.Q.shape:
                return False
            table = data["Q"]
            if not np.issubdtype(table.dtype, np.number) or np.iscomplexobj(table) or not np.isfinite(table).all():
                raise ValueError("Q checkpoint table must contain finite real numbers")
            tau = self.softmax_tau
            if "tau" in data:
                values = np.asarray(data["tau"])
                if values.size != 1 or not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
                    raise ValueError("Q checkpoint tau must be one finite positive number")
                tau = float(values.reshape(-1)[0])
                if not math.isfinite(tau) or tau <= 0:
                    raise ValueError("Q checkpoint tau must be one finite positive number")
                tau = min(self.softmax_tau_max, max(self.softmax_tau_min, tau))
            # Commit only after every checkpoint field has passed validation.
            table = np.asarray(table, dtype=float).copy()
        self.Q = table
        self.softmax_tau = tau
        return True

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


class QAssistedALNS(BaseALNS):
    n_states = Q_ASSISTED_STATE_COUNT
    destroy_strength = [1.0]

    def __init__(self, dataset: Any, selector: QLearningActionSelector | None = None, q_config: QAssistedConfig | None = None) -> None:
        self.q_config = q_config or QAssistedConfig()
        super().__init__(dataset=dataset, elite_size=self.q_config.elite_size)
        self.actions = curated_actions()
        self.n_actions = len(self.actions)
        self._neighbor_action_ids = set(neighbor_action_ids(self.actions))
        self.destroy_ops = [a[1] for a in self.actions]
        self.repair_ops = [a[2] for a in self.actions]
        self.selector = selector or QLearningActionSelector(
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

    def _ablation_enabled(self, mechanism):
        return bool(
            getattr(config, "ALNS_Q_ABLATION_CONFIG", {}).get(mechanism, True)
        )

    def _update_selector(self, state, action_id, reward, next_state):
        if not self._ablation_enabled("use_q_values"):
            return 0.0
        return self.selector.update(state, action_id, reward, next_state)

    def _print_config_header(self, total_iters):
        dataset_name = getattr(self.dataset, "csv_filename", "dataset")
        print("[ALNS-Q-CONFIG]")
        print(f"  dataset: {dataset_name}")
        print(f"  iterations={total_iters}")
        print(f"  state_count={self.n_states} | action_count={self.n_actions}")
        print(
            "  selector: "
            f"alpha={self.selector.alpha} | "
            f"gamma={self.selector.gamma} | "
            f"tau={self.selector.softmax_tau} | "
            f"tau_min={self.selector.softmax_tau_min} | "
            f"tau_decay={self.selector.softmax_tau_decay}"
        )
        print(
            "  bridge: "
            f"soft_steps={config.ALNS_Q_CONFIG.get('soft_infeasible_max_steps')} | "
            f"soft_tw={config.ALNS_Q_CONFIG.get('soft_infeasible_tw_hours')} | "
            f"soft_over={config.ALNS_Q_CONFIG.get('soft_infeasible_overload_ratio')} | "
            f"strategic_tw={config.ALNS_Q_CONFIG.get('strategic_infeasible_tw_hours')} | "
            f"strategic_over={config.ALNS_Q_CONFIG.get('strategic_infeasible_overload_ratio')} | "
            f"accept_prob={config.ALNS_Q_CONFIG.get('strategic_bridge_accept_prob')}"
        )
        print(
            "  neighbor: "
            f"enable_ratio={getattr(config, 'ALNS_Q_NEIGHBOR_ENABLE_RATIO', 'NA')} | "
            f"early_probe={getattr(config, 'ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB', 'NA')}"
        )
        ablation = getattr(config, "ALNS_Q_ABLATION_CONFIG", {})
        print(
            "  ablation: "
            + " | ".join(f"{name}={bool(value)}" for name, value in ablation.items())
        )

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def _choose_destroy_q(self, state):
        n = len(self.dataset.debris_indices)
        base_q = int(round(0.16 * n))
        s_bin, c_bin, p_bin = state_components(state)
        if s_bin == 0:
            base_q -= 1
        elif s_bin == 2:
            base_q += 1
        if c_bin == 1:
            base_q += 1
        elif c_bin == 2:
            base_q -= 1
        if p_bin == 1:
            base_q -= 1
        elif p_bin == 2:
            base_q -= 2
        q_min = max(4, getattr(config, "DESTROY_Q_MIN_ABS", 5))
        q_max = min(n, max(q_min, getattr(config, "DESTROY_Q_MAX_ABS", 9)))
        return max(q_min, min(q_max, base_q))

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
        if name == "weak_route_removal":
            return destroy_op(candidate, self.dataset)
        if name == "route_removal":
            return self._targeted_route_removal(candidate)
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

    def _allowed_action_ids(self, state, iteration, total_iterations, has_feasible, in_repair_window=False):
        allowed = list(range(self.n_actions))
        s_bin, c_bin, p_bin = state_components(state)
        has_neighbor_data = np.isfinite(self.neighbor_graph).any()
        if (
            (not self._ablation_enabled("use_neighbor"))
            or (not scheduled_neighbor_enabled(iteration, total_iterations))
            or (not has_neighbor_data)
        ):
            allowed = [idx for idx in allowed if idx not in self._neighbor_action_ids]
        if not has_feasible:
            filtered = []
            for idx in allowed:
                _, destroy_op, _ = self.actions[idx]
                if destroy_op.__name__ in ROUTE_DESTROY_NAMES:
                    continue
                filtered.append(idx)
            if filtered:
                allowed = filtered
        if c_bin == 2 and not in_repair_window:
            # Post-compact solutions should be polished, not repeatedly opened
            # by route-level destruction unless the state later exposes a weak route again.
            filtered = [
                idx for idx in allowed
                if self.actions[idx][1].__name__ not in ROUTE_DESTROY_NAMES
            ]
            if filtered:
                allowed = filtered
        # soft gating rat nhe: tranh tw_conflict qua som khi chua co ap luc.
        if c_bin == 1 and p_bin == 0 and s_bin == 0:
            filtered = []
            for idx in allowed:
                _, destroy_op, _ = self.actions[idx]
                if destroy_op.__name__ == "time_window_conflict_removal":
                    continue
                filtered.append(idx)
            if filtered:
                allowed = filtered
        return allowed if allowed else list(range(self.n_actions))

    def _recent_rates(self, recent_outcomes):
        n = max(1, len(recent_outcomes))
        accepted = sum(1 for r in recent_outcomes if r.get("accepted"))
        improved = sum(1 for r in recent_outcomes if r.get("improved_best"))
        drop_attempts = sum(1 for r in recent_outcomes if r.get("candidate_drop"))
        drop_rejects = sum(1 for r in recent_outcomes if r.get("candidate_drop") and not r.get("accepted"))
        return {
            "accepted_no_best_rate": max(0.0, accepted - improved) / n,
            "best_improve_rate": improved / n,
            "candidate_drop_reject_rate": drop_rejects / max(1, drop_attempts),
            "topology_change_attempt_rate": drop_attempts / n,
        }

    def _search_phase_signal(self, stagnation, recent_outcomes, compact_refine_steps=0):
        if compact_refine_steps > 0:
            return 3  # post_escape_refine
        rates = self._recent_rates(recent_outcomes)
        if rates["best_improve_rate"] > 0.0:
            return 0  # improving
        b1, b2 = config.ALNS_Q_CONFIG.get("stagnation_bins", (800, 4000))
        if (
            stagnation >= b1
            and rates["accepted_no_best_rate"] >= float(config.ALNS_Q_CONFIG.get("exhausted_accept_rate", 0.12))
        ):
            if (
                rates["topology_change_attempt_rate"] > 0.01
                and rates["candidate_drop_reject_rate"] >= float(config.ALNS_Q_CONFIG.get("topology_blocked_reject_rate", 0.70))
            ):
                return 2  # topology_blocked
            return 1  # local_plateau
        if stagnation >= b2:
            return 1
        return 0

    def _action_bias(
        self,
        action_id,
        state,
        stagnation,
        no_drop_streak,
        compact_refine_steps=0,
        bridge_fail_streak=0,
        search_phase_signal=0,
    ):
        s_bin, c_bin, p_bin = state_components(state)
        action_name, destroy_op, _ = self.actions[action_id]
        dname = destroy_op.__name__
        bias = 0.0

        if c_bin == 1:
            if dname in ROUTE_DESTROY_NAMES:
                bias += 0.32
            if dname == "shaw_removal":
                bias += 0.20
            if dname == "load_balanced_removal":
                bias += 0.08
            if dname == "route_pair_tail_removal":
                bias += 0.10
            if dname in {"random_removal", "time_window_conflict_removal"} and p_bin == 0:
                bias -= 0.15
        elif c_bin == 2:
            if dname in ROUTE_DESTROY_NAMES:
                bias -= 0.70
            if dname == "load_balanced_removal":
                bias -= 0.18
            if dname in {"neighbor_graph_removal", "shaw_removal", "bad_edge_removal", "boundary_removal", "feasibility_repair_removal"}:
                bias += 0.24
            if dname == "route_pair_tail_removal":
                bias += 0.30
            if "struct_regret3" in action_name or action_name.endswith("+regret2"):
                bias += 0.10
        elif dname in ROUTE_DESTROY_NAMES:
            bias -= 0.18
        if p_bin == 0 and dname == "feasibility_repair_removal":
            # This operator is for repairing near-feasible bridges. When the
            # solution has no pressure, it behaves like a weak local shake and
            # should not steal mass from shaw/neighbor/boundary refinement.
            bias -= 0.30
        if p_bin == 1:
            if dname in {"time_window_conflict_removal", "boundary_removal", "bad_edge_removal", "feasibility_repair_removal"}:
                bias += 0.22
        elif p_bin == 2:
            if dname in ROUTE_DESTROY_NAMES:
                bias -= 0.45
            if dname in {"neighbor_graph_removal", "shaw_removal", "bad_edge_removal", "boundary_removal", "feasibility_repair_removal"}:
                bias += 0.28
            if dname == "feasibility_repair_removal":
                bias += 0.26
            if dname == "route_pair_tail_removal":
                bias += 0.18
            if "temporal_corridor" in action_name or action_name.endswith("+regret2"):
                bias += 0.12
        if s_bin >= 2 or no_drop_streak >= int(config.ALNS_Q_CONFIG.get("no_drop_refine_steps", 1200)):
            if dname in {"random_removal", "boundary_removal", "time_window_conflict_removal"}:
                bias += 0.20
            if dname in {"neighbor_graph_removal", "shaw_removal", "bad_edge_removal", "route_pair_tail_removal", "feasibility_repair_removal"}:
                bias += 0.14
            if dname in {"load_balanced_removal"}:
                bias -= 0.15
            # If consolidation has failed for a long streak, keep it available
            # but stop letting route-drop dominate the selector.
            if dname in ROUTE_DESTROY_NAMES:
                bias -= 0.42
        if s_bin == 0 and stagnation < int(config.ALNS_Q_CONFIG.get("stagnation_bins", (800, 4000))[0]):
            if dname == "random_removal":
                bias -= 0.18

        if compact_refine_steps > 0:
            if dname in ROUTE_DESTROY_NAMES or dname == "load_balanced_removal":
                bias -= 0.55
            if dname in {"shaw_removal", "boundary_removal", "neighbor_graph_removal", "time_window_conflict_removal", "bad_edge_removal"}:
                bias += 0.42
            if action_name.endswith("+regret2"):
                bias += 0.20
            if "struct_regret3" in action_name or "fuel_regret" in action_name:
                bias -= 0.22

        if bridge_fail_streak >= int(config.ALNS_Q_CONFIG.get("bridge_fail_threshold", 2)):
            if dname in ROUTE_DESTROY_NAMES:
                bias -= 0.65
            if dname == "load_balanced_removal":
                bias -= 0.25
            if dname in {"shaw_removal", "neighbor_graph_removal", "bad_edge_removal", "boundary_removal", "time_window_conflict_removal"}:
                bias += 0.28
            if action_name.endswith("+regret2"):
                bias += 0.12

        if search_phase_signal == 1:
            # Local exploitation is producing accepted moves but no new best:
            # move probability mass toward deeper topology-aware refinement.
            if dname in {"shaw_removal", "neighbor_graph_removal", "boundary_removal", "route_pair_tail_removal"}:
                bias += 0.34
            if dname in {"time_window_conflict_removal", "feasibility_repair_removal"} and p_bin == 0:
                bias -= 0.22
            if dname == "bad_edge_removal":
                bias += 0.10
        elif search_phase_signal == 2:
            # Route-drop/topology-changing candidates are being rejected; keep
            # them available but shift toward operators that can repair bridges.
            if dname in {"shaw_removal", "neighbor_graph_removal", "boundary_removal", "feasibility_repair_removal"}:
                bias += 0.38
            if dname in ROUTE_DESTROY_NAMES or dname == "load_balanced_removal":
                bias += 0.14
            if "temporal_corridor" in action_name or action_name.endswith("+regret2"):
                bias += 0.12
        elif search_phase_signal == 3:
            if dname in ROUTE_DESTROY_NAMES or dname == "load_balanced_removal":
                bias -= 0.50
            if dname in {"shaw_removal", "neighbor_graph_removal", "boundary_removal", "bad_edge_removal"}:
                bias += 0.36

        # uu tien nhe cac combo regret2 de on dinh chat luong.
        if action_name.endswith("+regret2"):
            bias += 0.06
        return float(bias)

    def _soft_mode_weights(
        self,
        state,
        stagnation,
        no_drop_streak,
        compact_refine_steps=0,
        bridge_fail_streak=0,
        search_phase_signal=0,
    ):
        s_bin, c_bin, p_bin = state_components(state)
        w = {"consolidate": 0.30, "refine": 0.50, "escape": 0.20}
        if c_bin == 1:
            w["consolidate"] += 0.25
            w["refine"] -= 0.15
        elif c_bin == 2:
            w["consolidate"] -= 0.25
            w["refine"] += 0.30
        if p_bin == 1:
            w["refine"] += 0.10
        elif p_bin == 2:
            w["consolidate"] -= 0.25
            w["refine"] += 0.25
            w["escape"] += 0.10
        if s_bin >= 2 or no_drop_streak >= int(config.ALNS_Q_CONFIG.get("no_drop_refine_steps", 1200)):
            w["escape"] += 0.30
            w["refine"] += 0.10
            w["consolidate"] -= 0.25
        if stagnation <= int(config.ALNS_Q_CONFIG.get("stagnation_bins", (800, 4000))[0]):
            w["refine"] += 0.10
            w["escape"] -= 0.05
        if compact_refine_steps > 0:
            w["refine"] += 0.45
            w["consolidate"] -= 0.35
            w["escape"] -= 0.05

        # lower bound de khong mode nao bi triá»‡t tiÃªu hoÃ n toÃ n
        if bridge_fail_streak >= int(config.ALNS_Q_CONFIG.get("bridge_fail_threshold", 2)):
            w["refine"] += 0.45
            w["escape"] += 0.15
            w["consolidate"] -= 0.45

        if search_phase_signal == 1:
            w["refine"] += 0.35
            w["escape"] += 0.10
            w["consolidate"] -= 0.15
        elif search_phase_signal == 2:
            w["refine"] += 0.30
            w["escape"] += 0.20
            w["consolidate"] += 0.05
        elif search_phase_signal == 3:
            w["refine"] += 0.50
            w["consolidate"] -= 0.35
            w["escape"] -= 0.05

        for k in w:
            w[k] = max(0.05, float(w[k]))
        norm = sum(w.values())
        return {k: v / norm for k, v in w.items()}

    def _mode_bonus(self, action_id, mode_weights):
        _, destroy_op, _ = self.actions[action_id]
        dname = destroy_op.__name__

        consolidate_ops = ROUTE_DESTROY_NAMES | {"load_balanced_removal", "shaw_removal"}
        refine_ops = {
            "neighbor_graph_removal",
            "shaw_removal",
            "bad_edge_removal",
            "boundary_removal",
            "route_pair_tail_removal",
            "feasibility_repair_removal",
        }
        escape_ops = {"random_removal", "boundary_removal", "time_window_conflict_removal", "bad_edge_removal"}

        bonus = 0.0
        bonus += mode_weights["consolidate"] * (0.35 if dname in consolidate_ops else -0.05)
        bonus += mode_weights["refine"] * (0.22 if dname in refine_ops else -0.03)
        bonus += mode_weights["escape"] * (0.30 if dname in escape_ops else -0.04)
        return float(bonus)

    def _select_action(
        self,
        state,
        allowed_action_ids,
        stagnation,
        no_drop_streak,
        compact_refine_steps=0,
        bridge_fail_streak=0,
        search_phase_signal=0,
    ):
        if not allowed_action_ids:
            return self.selector.random_action()
        tau = max(1e-6, self.selector.softmax_tau)
        q_row = self.selector.Q[state]
        mode_weights = self._soft_mode_weights(
            state,
            stagnation,
            no_drop_streak,
            compact_refine_steps,
            bridge_fail_streak,
            search_phase_signal,
        )
        selected_mode = max(mode_weights.items(), key=lambda kv: kv[1])[0]
        logits = []
        ids = []
        for aid in allowed_action_ids:
            score = (
                (q_row[aid] if self._ablation_enabled("use_q_values") else 0.0)
                + self._action_bias(
                    aid,
                    state,
                    stagnation,
                    no_drop_streak,
                    compact_refine_steps,
                    bridge_fail_streak,
                    search_phase_signal,
                )
                + self._mode_bonus(aid, mode_weights)
            )
            logits.append(score)
            ids.append(aid)
        logits_arr = np.asarray(logits, dtype=float)
        logits_arr = logits_arr - np.max(logits_arr)
        exp_q = np.exp(logits_arr / tau)
        probs = exp_q / np.sum(exp_q)
        idx = int(np.random.choice(len(ids), p=probs))
        aid = ids[idx]
        return {
            "action_id": aid,
            "mode": selected_mode,
            "q_value": float(self.selector.Q[state, aid]),
        }

    def _maybe_force_early_neighbor(self, iteration, total_iterations, allowed_actions):
        # Cho neighbor hoc som mot chut truoc moc enable chinh thuc.
        if not self._ablation_enabled("use_neighbor"):
            return None
        if scheduled_neighbor_enabled(iteration, total_iterations):
            return None
        probe_prob = float(getattr(config, "ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB", 0.08))
        if probe_prob <= 0.0 or random.random() >= probe_prob:
            return None
        if not np.isfinite(self.neighbor_graph).any():
            return None
        # Neighbor is intentionally removed from allowed_actions before the scheduled
        # enable point, so early probing must bypass that schedule gate.
        neighbor_candidates = sorted(self._neighbor_action_ids)
        if not neighbor_candidates:
            return None
        return {"action_id": random.choice(neighbor_candidates), "mode": "early_neighbor_probe"}

    def _bridge_repair_action_ids(self):
        repair_destroy_names = {
            "feasibility_repair_removal",
            "shaw_removal",
            "neighbor_graph_removal",
            "bad_edge_removal",
            "boundary_removal",
            "time_window_conflict_removal",
        }
        return [
            idx
            for idx, (_, destroy_op, _) in enumerate(self.actions)
            if (
                destroy_op.__name__ in repair_destroy_names
                and (
                    self._ablation_enabled("use_neighbor")
                    or destroy_op.__name__ != "neighbor_graph_removal"
                )
            )
        ]

    def _is_bridge_recoverable(self, old_routes, candidate_routes, over_ratio, tw_hours):
        if (
            (not self._ablation_enabled("use_bridge"))
            or (not bool(config.ALNS_Q_CONFIG.get("bridge_recovery_enabled", True)))
        ):
            return False
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in candidate_routes if r)
        if new_used >= old_used:
            return False
        max_over = float(config.ALNS_Q_CONFIG.get("bridge_recovery_overload_ratio", 0.08))
        max_tw = float(config.ALNS_Q_CONFIG.get("bridge_recovery_tw_hours", 8.0))
        return over_ratio <= max_over and tw_hours <= max_tw

    def _recover_compact_bridge(
        self,
        bridge_solution,
        old_routes,
        best_feasible_cost,
        iteration,
        total_iterations,
        stagnation,
        no_drop_streak,
    ):
        """Bounded RL-only repair rollout for fewer-route infeasible bridges."""
        max_steps = int(config.ALNS_Q_CONFIG.get("bridge_recovery_steps", 12))
        if max_steps <= 0:
            return bridge_solution, 0, [], False

        repair_ids = self._bridge_repair_action_ids()
        if not repair_ids:
            return bridge_solution, 0, [], False

        current = bridge_solution.copy()
        evaluate_solution(current, self.dataset)
        current_report = route_constraint_report(current.routes, self.dataset)
        current_over, current_tw = self._soft_infeasible_metrics(current.routes, report=current_report)
        current_score = current_tw + 20.0 * current_over
        trace = []
        no_progress_steps = 0
        min_progress = float(config.ALNS_Q_CONFIG.get("bridge_recovery_min_progress", 0.05))
        max_no_progress = int(config.ALNS_Q_CONFIG.get("bridge_recovery_max_no_progress", 2))

        for _ in range(max_steps):
            if solution_is_feasible(current.routes, self.dataset):
                return current, len(trace), trace, True

            repair_state = compute_state(
                max(0, stagnation),
                old_routes,
                current.routes,
                self.dataset,
                report=current_report,
            )
            allowed = [
                idx
                for idx in self._allowed_action_ids(
                    repair_state,
                    iteration,
                    total_iterations,
                    has_feasible=True,
                    in_repair_window=True,
                )
                if idx in repair_ids
            ] or repair_ids

            sel = self._select_action(repair_state, allowed, stagnation, no_drop_streak, compact_refine_steps=0)
            aid = sel["action_id"]
            action_name, destroy_op, repair_op = self.actions[aid]
            trace.append(action_name)

            q = max(2, min(6, self._choose_destroy_q(repair_state)))
            if destroy_op.__name__ == "feasibility_repair_removal":
                q = max(2, min(5, q))
            elif destroy_op.__name__ in {"boundary_removal", "time_window_conflict_removal"}:
                q = max(3, min(6, q))

            trial = current.copy()
            trial_old_routes = [r[:] for r in current.routes]
            trial_old_edges = route_edges(trial_old_routes)
            original_routes = {node: ri for ri, route in enumerate(trial_old_routes) for node in route}
            removed = self._apply_destroy(
                destroy_op,
                trial,
                q,
                best_feasible_cost,
                prioritize_consolidation=False,
            )
            self._prepare_repair_context(current, trial, removed, destroy_op.__name__)
            trial = repair_op(
                trial,
                self.dataset,
                evaluate_solution,
                removed,
                original_routes=original_routes,
                old_edges=trial_old_edges,
                old_cost=current.cost,
                forbid_empty_route_insert=True,
            )
            evaluate_solution(trial, self.dataset)
            trial_report = route_constraint_report(trial.routes, self.dataset)
            trial_over, trial_tw = self._soft_infeasible_metrics(trial.routes, report=trial_report)
            trial_score = trial_tw + 20.0 * trial_over
            trial_feasible = solution_is_feasible(trial.routes, self.dataset)

            next_repair_state = compute_state(
                max(0, stagnation),
                old_routes,
                trial.routes,
                self.dataset,
                report=trial_report,
            )
            progress = current_score - trial_score
            repair_reward = float(np.clip(0.45 * progress, -1.2, 1.8))
            if trial_feasible:
                repair_reward += 3.0
            elif progress <= 0.0:
                repair_reward -= 0.25
            self._update_selector(repair_state, aid, repair_reward, next_repair_state)

            if trial_feasible:
                return trial, len(trace), trace, True

            accept_repair = progress >= min_progress or trial.cost < current.cost
            if accept_repair:
                current = trial
                current_report = trial_report
                current_score = trial_score
                no_progress_steps = 0
            else:
                no_progress_steps += 1
                if no_progress_steps >= max_no_progress:
                    break

        return current, len(trace), trace, solution_is_feasible(current.routes, self.dataset)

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
        infeasible_bridge_accepted,
        violation_progress=0.0,
        candidate_over_ratio=0.0,
        candidate_tw_hours=0.0,
        bridge_quality=0.0,
        old_feasible=True,
        compact_class="not_compact",
        bridge_recovered=False,
        search_phase_signal=0,
    ):
        delta = (old_cost - candidate_cost) / max(abs(old_cost), 1e-9)
        if old_feasible:
            reward = float(np.clip(28.0 * delta, -2.5, 2.5))
        else:
            reward = float(np.clip(8.0 * delta, -1.0, 1.0))
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in env_routes if r)
        vessel_delta = old_used - new_used
        vessel_drop_reward = float(config.ALNS_Q_CONFIG.get("vessel_drop_reward", 2.8))
        vessel_increase_penalty = float(config.ALNS_Q_CONFIG.get("vessel_increase_penalty", 1.0))
        if vessel_delta > 0:
            if candidate_feasible:
                reward += (vessel_drop_reward + 1.0) * vessel_delta
            elif accepted:
                # Soft-infeasible vessel drops are useful bridges, but should not
                # receive the same credit as an already feasible compact solution.
                reward += 0.35 * vessel_drop_reward * vessel_delta
        elif vessel_delta < 0:
            reward -= vessel_increase_penalty * abs(vessel_delta)
        fleet_count = len(getattr(self.dataset, "fleets", []))
        if (
            fleet_count > 0
            and new_used < fleet_count
            and old_used == new_used
            and accepted
            and candidate_feasible
            and candidate_cost < old_cost
        ):
            reward += 0.45
        if candidate_feasible and improved_best:
            reward += 8.0
        if bridge_recovered and candidate_feasible:
            reward += 2.0
        if accepted:
            if compact_class == "compact_good":
                reward += 0.75
            elif compact_class == "compact_feasible_expensive":
                reward -= 0.35
            elif compact_class in {"compact_bridge_light", "compact_bridge"}:
                reward += 0.35
            elif compact_class == "compact_medium":
                reward -= 0.35
            elif compact_class == "compact_dirty":
                reward -= 1.25
        if accepted and candidate_feasible:
            if improved_best or candidate_cost < old_cost:
                reward += 0.25
            elif novelty >= 0.15:
                reward += 0.08
            else:
                reward -= 0.10
        elif accepted and not candidate_feasible:
            reward -= 0.25
            if infeasible_bridge_accepted:
                reward += 0.90
                max_over = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
                max_tw = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
                over_quality = max(0.0, 1.0 - candidate_over_ratio / max(max_over, 1e-9))
                tw_quality = max(0.0, 1.0 - candidate_tw_hours / max(max_tw, 1e-9))
                reward += 0.25 * over_quality + 0.25 * tw_quality
                if bridge_quality <= 1.0:
                    reward += 0.35 * (1.0 - bridge_quality)
                else:
                    reward -= min(0.75, 0.20 * (bridge_quality - 1.0))
            if violation_progress > 0.0:
                reward += min(1.8, 0.90 * violation_progress)
            elif violation_progress < -0.05:
                reward -= 0.35
        else:
            reward -= 0.35
        if accepted:
            reward += 0.45 * max(0.0, novelty - 0.15)
        if accepted and repeated_signature and not improved_best:
            reward -= 1.1
        if accepted and candidate_feasible and (candidate_cost >= old_cost * 0.9999) and novelty < 0.03:
            reward -= 1.1
        if accepted and novelty < 0.05 and removed_count >= 4:
            reward -= 0.35
        if stagnation_steps >= int(config.ALNS_Q_CONFIG.get("stagnation_bins", (800, 4000))[1]) and accepted and novelty >= 0.20:
            reward += 0.35
        if (
            search_phase_signal in {1, 2}
            and accepted
            and candidate_feasible
            and not improved_best
            and new_used == old_used
        ):
            reward -= float(config.ALNS_Q_CONFIG.get("plateau_fake_exploit_penalty", 0.25))
        if (
            search_phase_signal == 2
            and new_used < old_used
            and not candidate_feasible
            and (infeasible_bridge_accepted or compact_class in {"compact_bridge_light", "compact_bridge"})
        ):
            reward += float(config.ALNS_Q_CONFIG.get("topology_bridge_reward", 0.35))
        clip_low = float(config.ALNS_Q_CONFIG.get("reward_clip_low", -6.0))
        clip_high = float(config.ALNS_Q_CONFIG.get("reward_clip_high", 12.0))
        return float(np.clip(reward, clip_low, clip_high))

    def _soft_infeasible_metrics(self, routes, report=None):
        report = report if report is not None else route_constraint_report(routes, self.dataset)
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

    def _compact_candidate_class(self, candidate_feasible, old_used, new_used, old_cost, candidate_cost, over_ratio, tw_hours):
        fleet_count = len(getattr(self.dataset, "fleets", []))
        is_compact = fleet_count > 0 and new_used < fleet_count
        if not is_compact:
            return "not_compact"
        if candidate_feasible:
            # A compact feasible candidate may need a short refinement window
            # before it becomes best, but very expensive compact routes should
            # not be treated as a success signal.
            if candidate_cost <= old_cost * float(config.ALNS_Q_CONFIG.get("compact_good_cost_relax", 1.08)):
                return "compact_good"
            return "compact_feasible_expensive"
        if tw_hours <= 0.5 and over_ratio <= 0.02:
            return "compact_bridge_light"
        if tw_hours <= 2.0 and over_ratio <= 0.05:
            return "compact_bridge"
        if tw_hours <= 5.0 and over_ratio <= 0.08:
            return "compact_medium"
        return "compact_dirty"

    def _is_strategic_bridge_candidate(self, old_cost, old_routes, candidate_routes, candidate_cost, over_ratio, tw_hours):
        if not self._ablation_enabled("use_bridge"):
            return False
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in candidate_routes if r)
        if new_used >= old_used:
            return False
        if not math.isfinite(candidate_cost):
            return False
        max_over = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
        max_tw = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
        # candidate_cost already includes infeasibility penalties. For a route
        # consolidation bridge, reject by constraint quality, not by penalized
        # cost ratio; the repair window will either recover feasibility or roll
        # back quickly.
        return over_ratio <= max_over and tw_hours <= max_tw

    def _accept_strategic_bridge(self, candidate_cost, old_cost, temperature):
        prob = float(config.ALNS_Q_CONFIG.get("strategic_bridge_accept_prob", 0.75))
        # If the penalized cost is not worse, take it. Otherwise use a high but
        # bounded probability so RL can observe repair trajectories without
        # deterministically accepting every bad route-drop.
        if candidate_cost <= old_cost:
            return True
        if random.random() < max(0.0, min(1.0, prob)):
            return True
        bridge_temp = max(
            temperature * float(config.ALNS_Q_CONFIG.get("strategic_infeasible_temp_mult", 2.0)),
            self.q_config.restart_temperature_floor,
        )
        return self.accept(candidate_cost, old_cost, bridge_temp)

    def _is_soft_infeasible_after_drop(self, old_routes, candidate_routes, over_ratio=None, tw_hours=None):
        if not self._ablation_enabled("use_bridge"):
            return False
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in candidate_routes if r)
        if new_used >= old_used:
            return False
        if over_ratio is None or tw_hours is None:
            over_ratio, tw_hours = self._soft_infeasible_metrics(candidate_routes)
        max_over = float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
        max_tw = float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
        return (over_ratio <= max_over) and (tw_hours <= max_tw)

    def solve(
        self,
        iterations: int | None = None,
        time_limit_seconds: float | None = None,
        schedule_iterations: int | None = None,
        **_: Any,
    ):
        cfg = self.q_config
        episodes = 1
        steps_per_episode = int(
            iterations if iterations is not None else config.ALNS_Q_CONFIG["iterations"]
        )
        total_iters = episodes * steps_per_episode
        time_limit_seconds = self.resolve_time_limit_seconds(
            self.dataset, time_limit_seconds
        )
        if schedule_iterations is None:
            configured_schedule = int(config.ALNS_Q_CONFIG.get("schedule_iterations", 20000))
            if time_limit_seconds is not None:
                # In time-budgeted runs the iteration cap is intentionally huge.
                # Use the calibrated schedule horizon for warmup and neighbor activation.
                schedule_iterations = min(total_iters, configured_schedule)
            else:
                schedule_iterations = min(
                    total_iters,
                    int(config.ALNS_Q_CONFIG.get("iterations", total_iters)),
                    configured_schedule,
                )
        schedule_iterations = max(1, int(schedule_iterations))
        warmup_iterations = max(
            0,
            min(
                int(cfg.warmup_iterations),
                int(cfg.warmup_fraction * schedule_iterations),
            ),
        )
        log_every = max(1, int(getattr(config, "PROGRESS_LOG_EVERY", 500)))
        if os.getenv("MAIN_PRINT_ALNS_Q_CONFIG", "true").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }:
            self._print_config_header(total_iters)

        self.selector.reset()
        t0 = time.perf_counter()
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
        true_best_iter = 0
        state = compute_state(0, solution.routes, solution.routes, self.dataset)
        temperature = cfg.initial_temperature
        history = []
        last_history_row = None
        operator_stats = {}
        completed_iterations = 0
        action_freq = {i: 0 for i in range(self.n_actions)}
        soft_repair_steps = 0
        soft_anchor = None
        recent_signatures = []
        recent_signature_set = set()
        signature_window = int(config.ALNS_Q_CONFIG.get("signature_window", 80))
        no_drop_streak = 0
        compact_refine_steps = 0
        bridge_fail_streak = 0
        exhausted_window = int(config.ALNS_Q_CONFIG.get("exhausted_window", 500))
        recent_outcomes = deque(maxlen=max(50, exhausted_window))
        stop_requested = False
        stopping_reason = "iteration_limit"

        for ep in range(episodes):
            for step in range(steps_per_episode):
                if self.time_limit_reached(t0, time_limit_seconds):
                    stop_requested = True
                    stopping_reason = "time_limit"
                    break
                iteration = ep * steps_per_episode + step
                policy_iteration = min(iteration, schedule_iterations)
                old_cost = solution.cost
                old_routes = [r[:] for r in solution.routes]
                old_edges = route_edges(old_routes)
                original_routes = {node: ri for ri, route in enumerate(old_routes) for node in route}
                stagnation = iteration - true_best_iter
                search_phase_signal = self._search_phase_signal(
                    stagnation,
                    recent_outcomes,
                    compact_refine_steps=compact_refine_steps,
                )
                phase_rates = self._recent_rates(recent_outcomes)
                has_feasible = current_feasible or (best_feasible_solution is not None)
                allowed_actions = self._allowed_action_ids(
                    state,
                    policy_iteration,
                    schedule_iterations,
                    has_feasible=has_feasible,
                    in_repair_window=(soft_repair_steps > 0 and not current_feasible),
                )
                early_probe_sel = self._maybe_force_early_neighbor(
                    policy_iteration, schedule_iterations, allowed_actions
                )
                if early_probe_sel is not None:
                    sel = early_probe_sel
                elif policy_iteration < warmup_iterations:
                    sel = self.selector.random_action(allowed_actions)
                else:
                    sel = self._select_action(
                        state,
                        allowed_actions,
                        stagnation,
                        no_drop_streak,
                        compact_refine_steps,
                        bridge_fail_streak,
                        search_phase_signal,
                    )
                action_id = sel["action_id"]
                action_freq[action_id] += 1
                action_name, destroy_op, repair_op = self.actions[action_id]

                q = self._choose_destroy_q(state)
                if destroy_op.__name__ == "boundary_removal":
                    q = max(4, min(7, q))
                if destroy_op.__name__ == "load_balanced_removal":
                    q = max(3, min(6, q))
                if destroy_op.__name__ == "route_pair_tail_removal":
                    q = max(4, min(6, q))
                if destroy_op.__name__ == "feasibility_repair_removal":
                    q = max(2, min(5, q))
                s_bin, c_bin, p_bin = state_components(state)
                no_drop_limit = int(config.ALNS_Q_CONFIG.get("no_drop_refine_steps", 1200))
                soft_consolidate_prob = 0.10
                if c_bin == 1 and p_bin == 0:
                    soft_consolidate_prob = 0.72
                elif c_bin == 1:
                    soft_consolidate_prob = 0.45
                if no_drop_streak >= no_drop_limit or bridge_fail_streak >= int(config.ALNS_Q_CONFIG.get("bridge_fail_threshold", 2)):
                    soft_consolidate_prob = min(soft_consolidate_prob, 0.25)
                prioritize_consolidation = random.random() < soft_consolidate_prob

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
                    forbid_empty_route_insert=(c_bin == 1 and random.random() < 0.85),
                )
                evaluate_solution(candidate, self.dataset)
                candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)
                old_report = route_constraint_report(old_routes, self.dataset)
                candidate_report = route_constraint_report(candidate.routes, self.dataset)
                old_over_ratio, old_tw_hours = self._soft_infeasible_metrics(old_routes, report=old_report)
                candidate_over_ratio, candidate_tw_hours = self._soft_infeasible_metrics(candidate.routes, report=candidate_report)
                candidate_novelty = edge_diversity(old_routes, candidate.routes)
                old_violation_score = old_tw_hours + 20.0 * old_over_ratio
                candidate_violation_score = candidate_tw_hours + 20.0 * candidate_over_ratio
                violation_progress = old_violation_score - candidate_violation_score
                max_over = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
                max_tw = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
                bridge_quality = (
                    candidate_over_ratio / max(max_over, 1e-9)
                    + candidate_tw_hours / max(max_tw, 1e-9)
                )
                old_used = sum(1 for r in old_routes if r)
                new_used = sum(1 for r in candidate.routes if r)
                vessel_drop = new_used < old_used
                bridge_repair_attempts = 0
                bridge_repair_trace = []
                bridge_recovered = False

                if (
                    vessel_drop
                    and not candidate_feasible
                    and self._is_bridge_recoverable(
                        old_routes,
                        candidate.routes,
                        candidate_over_ratio,
                        candidate_tw_hours,
                    )
                ):
                    recovered, bridge_repair_attempts, bridge_repair_trace, bridge_recovered = (
                        self._recover_compact_bridge(
                            candidate,
                            old_routes,
                            best_feasible_cost,
                            policy_iteration,
                            schedule_iterations,
                            stagnation,
                            no_drop_streak,
                        )
                    )
                    if bridge_recovered:
                        candidate = recovered
                        evaluate_solution(candidate, self.dataset)
                        candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)
                        candidate_report = route_constraint_report(candidate.routes, self.dataset)
                        candidate_over_ratio, candidate_tw_hours = self._soft_infeasible_metrics(
                            candidate.routes,
                            report=candidate_report,
                        )
                        candidate_novelty = edge_diversity(old_routes, candidate.routes)
                        candidate_violation_score = candidate_tw_hours + 20.0 * candidate_over_ratio
                        violation_progress = old_violation_score - candidate_violation_score
                        bridge_quality = (
                            candidate_over_ratio / max(max_over, 1e-9)
                            + candidate_tw_hours / max(max_tw, 1e-9)
                        )
                        new_used = sum(1 for r in candidate.routes if r)
                        vessel_drop = new_used < old_used

                prev_best_feasible_cost = best_feasible_cost
                improved_best = False
                if candidate_feasible and candidate.cost < best_feasible_cost:
                    best_feasible_solution = candidate.copy()
                    best_feasible_cost = candidate.cost
                    best_iter = iteration
                    true_best_iter = iteration
                    improved_best = True

                compact_class = self._compact_candidate_class(
                    candidate_feasible,
                    old_used,
                    new_used,
                    old_cost,
                    candidate.cost,
                    candidate_over_ratio,
                    candidate_tw_hours,
                )
                current_feasible_before = current_feasible
                infeasible_bridge_accepted = False

                if candidate_feasible and not current_feasible:
                    accepted = True
                elif current_feasible and not candidate_feasible:
                    if self._is_soft_infeasible_after_drop(
                        old_routes,
                        candidate.routes,
                        over_ratio=candidate_over_ratio,
                        tw_hours=candidate_tw_hours,
                    ):
                        accepted = True
                        if soft_repair_steps == 0:
                            soft_anchor = solution.copy()
                        soft_repair_steps += 1
                        infeasible_bridge_accepted = True
                    elif self._is_strategic_bridge_candidate(
                        old_cost,
                        old_routes,
                        candidate.routes,
                        candidate.cost,
                        candidate_over_ratio,
                        candidate_tw_hours,
                    ):
                        accepted = self._accept_strategic_bridge(candidate.cost, old_cost, temperature)
                        if accepted:
                            if soft_repair_steps == 0:
                                soft_anchor = solution.copy()
                            soft_repair_steps += 1
                            infeasible_bridge_accepted = True
                    else:
                        accepted = False
                elif (
                    candidate_feasible
                    and vessel_drop
                    and candidate.cost <= old_cost * float(config.ALNS_Q_CONFIG.get("compact_accept_relax", 1.08))
                ):
                    accepted = True
                elif (not current_feasible) and (not candidate_feasible) and soft_repair_steps > 0:
                    max_over = float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
                    max_tw = float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
                    anchor_cost = soft_anchor.cost if soft_anchor is not None else old_cost
                    bridge_temp = max(
                        temperature * float(config.ALNS_Q_CONFIG.get("bridge_progress_temp_mult", 1.25)),
                        cfg.restart_temperature_floor,
                    )
                    if (candidate_over_ratio <= max_over) and (candidate_tw_hours <= max_tw):
                        accepted = (
                            violation_progress >= -0.02
                            or candidate.cost < old_cost
                            or candidate_novelty >= 0.12
                        )
                        if accepted:
                            soft_repair_steps += 1
                            infeasible_bridge_accepted = True
                    elif self._is_strategic_bridge_candidate(
                        anchor_cost,
                        old_routes,
                        candidate.routes,
                        candidate.cost,
                        candidate_over_ratio,
                        candidate_tw_hours,
                    ) and (candidate.cost < old_cost or self._accept_strategic_bridge(candidate.cost, old_cost, bridge_temp)):
                        accepted = True
                        soft_repair_steps += 1
                        infeasible_bridge_accepted = True
                    else:
                        accepted = False
                else:
                    accepted = self.accept(candidate.cost, old_cost, max(temperature, 1e-9))
                if accepted and candidate_feasible and (candidate.cost >= old_cost * 0.9999) and candidate_novelty < 0.03:
                    accepted = False
                bridge_failed = vessel_drop and (not candidate_feasible) and (not bridge_recovered)

                candidate_routes = [r[:] for r in candidate.routes]
                if accepted:
                    solution = candidate
                    current_feasible = candidate_feasible
                    env_routes = candidate_routes
                    env_report = candidate_report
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
                    if compact_class == "compact_good":
                        compact_refine_steps = int(config.ALNS_Q_CONFIG.get("compact_refine_steps", 250))
                    elif compact_refine_steps > 0:
                        compact_refine_steps -= 1
                    if vessel_drop and (candidate_feasible or bridge_recovered):
                        no_drop_streak = 0
                        bridge_fail_streak = 0
                    elif bridge_failed:
                        bridge_fail_streak += 1
                        no_drop_streak += 1
                        compact_refine_steps = max(
                            compact_refine_steps,
                            int(config.ALNS_Q_CONFIG.get("bridge_fail_refine_steps", 180)),
                        )
                    else:
                        no_drop_streak += 1
                        if bridge_fail_streak > 0 and (improved_best or candidate_feasible):
                            bridge_fail_streak = max(0, bridge_fail_streak - 1)
                else:
                    env_routes = old_routes
                    env_report = old_report
                    repeated_signature = False
                    if compact_refine_steps > 0:
                        compact_refine_steps -= 1
                    no_drop_streak += 1
                    if bridge_failed:
                        bridge_fail_streak += 1
                        compact_refine_steps = max(
                            compact_refine_steps,
                            int(config.ALNS_Q_CONFIG.get("bridge_fail_refine_steps", 180)),
                        )

                if candidate_feasible:
                    self._store_elite(elite_pool, candidate)
                if (
                    self._ablation_enabled("use_neighbor")
                    and accepted
                    and candidate_feasible
                    and candidate.cost <= 1.05 * best_feasible_cost
                ):
                    update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

                next_stagnation = max(0, iteration + 1 - true_best_iter)
                next_state = compute_state(next_stagnation, old_routes, env_routes, self.dataset, report=env_report)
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
                    infeasible_bridge_accepted,
                    violation_progress=violation_progress,
                    candidate_over_ratio=candidate_over_ratio,
                    candidate_tw_hours=candidate_tw_hours,
                    bridge_quality=bridge_quality,
                    old_feasible=current_feasible_before,
                    compact_class=compact_class,
                    bridge_recovered=bridge_recovered,
                    search_phase_signal=search_phase_signal,
                )
                td_error = self._update_selector(state, action_id, reward, next_state)
                self.selector.decay()
                if improved_best:
                    self.selector.softmax_tau = max(self.selector.softmax_tau_min, self.selector.softmax_tau * 0.97)
                elif stagnation >= int(config.ALNS_Q_CONFIG.get("stagnation_bins", (800, 4000))[1]):
                    self.selector.increase_tau(1.01)

                last_history_row = {
                    "iteration": iteration,
                    "time_elapsed": time.perf_counter() - t0,
                    "state": state,
                    "stagnation": stagnation,
                    "consolidation_state": c_bin,
                    "pressure_state": p_bin,
                    "action_id": action_id,
                    "action_name": action_name,
                    "reward": reward,
                    "accepted": accepted,
                    "candidate_feasible": candidate_feasible,
                    "current_feasible_before": current_feasible_before,
                    "current_feasible": current_feasible,
                    "current_feasible_after": current_feasible,
                    "old_cost": old_cost,
                    "candidate_cost": candidate.cost,
                    "cost": candidate.cost if candidate_feasible else float("inf"),
                    "best_cost": best_feasible_cost,
                    "best_before": prev_best_feasible_cost,
                    "best_after": best_feasible_cost,
                    "improved_best": improved_best,
                    "delta_cost": old_cost - candidate.cost if candidate_feasible else float("-inf"),
                    "best_delta": (
                        prev_best_feasible_cost - best_feasible_cost
                        if improved_best and math.isfinite(prev_best_feasible_cost)
                        else 0.0
                    ),
                    "edge_diversity": novelty,
                    "q": q,
                    "removed_count": len(removed),
                    "old_used_vessels": old_used,
                    "candidate_used_vessels": new_used,
                    "env_used_vessels": sum(1 for r in env_routes if r),
                    "vessel_delta": old_used - new_used,
                    "vessel_drop": vessel_drop,
                    "soft_bridge_accepted": (
                        accepted
                        and (not candidate_feasible)
                        and vessel_drop
                        and candidate_over_ratio <= float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
                        and candidate_tw_hours <= float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
                    ),
                    "infeasible_bridge_accepted": infeasible_bridge_accepted,
                    "candidate_over_ratio": candidate_over_ratio,
                    "candidate_tw_violation_h": candidate_tw_hours,
                    "old_violation_score": old_violation_score,
                    "candidate_violation_score": candidate_violation_score,
                    "violation_progress": violation_progress,
                    "bridge_quality": bridge_quality,
                    "bridge_recovered": bridge_recovered,
                    "bridge_repair_attempts": bridge_repair_attempts,
                    "bridge_repair_trace": "|".join(bridge_repair_trace),
                    "compact_class": compact_class,
                    "compact_refine_steps": compact_refine_steps,
                    "repeated_signature": repeated_signature,
                    "soft_repair_steps": soft_repair_steps,
                    "no_drop_streak": no_drop_streak,
                    "bridge_fail_streak": bridge_fail_streak,
                    "search_phase_signal": search_phase_signal,
                    "accepted_no_best_rate": phase_rates["accepted_no_best_rate"],
                    "candidate_drop_reject_rate": phase_rates["candidate_drop_reject_rate"],
                    "topology_change_attempt_rate": phase_rates["topology_change_attempt_rate"],
                    "td_error": td_error,
                    "mode": sel.get("mode", "softmax"),
                }
                completed_iterations = iteration + 1
                delta_cost = old_cost - candidate.cost if candidate_feasible else 0.0
                best_delta = (
                    prev_best_feasible_cost - best_feasible_cost
                    if improved_best and math.isfinite(prev_best_feasible_cost)
                    else 0.0
                )
                self._record_operator_event(
                    operator_stats,
                    action_name=action_name,
                    destroy_name=destroy_op.__name__,
                    repair_name=repair_op.__name__,
                    phase=self._phase_bin(iteration, total_iters),
                    mode=sel.get("mode", "softmax"),
                    state=state,
                    stagnation_state=s_bin,
                    consolidation_state=c_bin,
                    pressure_state=p_bin,
                    accepted=accepted,
                    candidate_feasible=candidate_feasible,
                    improved_current=candidate_feasible and candidate.cost < old_cost,
                    improved_best=improved_best,
                    vessel_drop=vessel_drop,
                    infeasible_bridge_accepted=infeasible_bridge_accepted,
                    bridge_recovered=bridge_recovered,
                    reward=reward,
                    delta_cost=delta_cost,
                    best_delta=best_delta,
                )
                self._append_sparse_history(
                    history,
                    last_history_row,
                    improved_best=improved_best,
                    force=(iteration == 0 or iteration == total_iters - 1),
                )
                recent_outcomes.append({
                    "accepted": bool(accepted),
                    "improved_best": bool(improved_best),
                    "candidate_drop": bool(vessel_drop),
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
                    state = compute_state(iteration - true_best_iter, solution.routes, solution.routes, self.dataset)
                    no_drop_streak = 0
                    compact_refine_steps = 0
                    bridge_fail_streak = 0

                if iteration - best_iter >= config.ALNS_Q_CONFIG.get("restart_stagnation", 2000) and elite_pool:
                    restarted = self._restart_from_elite(elite_pool)
                    if restarted is not None:
                        solution = restarted
                        current_feasible = solution_is_feasible(solution.routes, self.dataset)
                        state = compute_state(iteration - true_best_iter, solution.routes, solution.routes, self.dataset)
                        soft_repair_steps = 0
                        soft_anchor = None
                        no_drop_streak = 0
                        compact_refine_steps = 0
                        bridge_fail_streak = 0
                    self.selector.softmax_tau = max(self.selector.softmax_tau, 0.8)
                    temperature = max(temperature, cfg.restart_temperature_floor)
                    best_iter = iteration

                if ((iteration + 1) % log_every == 0) or (iteration == total_iters - 1):
                    used_vessels = sum(1 for r in solution.routes if r)
                    best_txt = f"{best_feasible_cost:.2f}" if best_feasible_solution is not None else "inf"
                    print(
                        f"    [ALNS-Q] iter {iteration + 1}/{total_iters} | "
                        f"curr={solution.cost:.2f} | best={best_txt} | "
                        f"feasible={current_feasible} | used={used_vessels} | "
                        f"tau={self.selector.softmax_tau:.3f}"
                    )
            if stop_requested:
                break

        exec_time = time.perf_counter() - t0
        self._ensure_final_history(history, last_history_row)
        run_metadata = {
            "time_limit_seconds": time_limit_seconds,
            "completed_iterations": completed_iterations,
            "stopping_reason": stopping_reason,
        }
        if best_feasible_solution is None:
            return {
                "initial_solution": initial_solution,
                "initial_cost": initial_cost,
                "final_solution": None,
                "final_cost": float("inf"),
                "final_routes": [],
                "execution_time": exec_time,
                "cost_history": history,
                "operator_stats": self._operator_stats_rows(operator_stats),
                "action_frequency": action_freq,
                **run_metadata,
            }
        return {
            "initial_solution": initial_solution,
            "initial_cost": initial_cost,
            "final_solution": best_feasible_solution,
            "final_cost": best_feasible_cost,
            "final_routes": best_feasible_solution.routes,
            "execution_time": exec_time,
            "cost_history": history,
            "operator_stats": self._operator_stats_rows(operator_stats),
            "action_frequency": action_freq,
            **run_metadata,
        }


ALNS_Q = QAssistedALNS

__all__ = ["ALNS_Q", "QAssistedALNS", "QLearningActionSelector", "QAssistedConfig"]


