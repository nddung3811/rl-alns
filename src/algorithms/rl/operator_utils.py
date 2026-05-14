from __future__ import annotations

import random

import config

from src.operators.destroy import (
    bad_edge_removal,
    boundary_removal,
    fuel_marginal_removal,
    load_balanced_removal,
    neighbor_graph_removal,
    random_removal,
    route_removal,
    shaw_removal,
    temporal_outlier_removal,
    time_window_conflict_removal,
)
from src.operators.repair import (
    fuel_regret_insert,
    regret3_insert,
    regret_insert,
    smart_regret_insert,
    structural_regret3_insert,
    temporal_corridor_regret,
)


def route_edges(routes):
    edges = set()
    for route_idx, route in enumerate(routes):
        if not route:
            continue
        prev = 0
        for node in route:
            edges.add((route_idx, prev, node))
            prev = node
        edges.add((route_idx, prev, 0))
    return edges


def edge_diversity(old_routes, new_routes):
    old_e = route_edges(old_routes)
    new_e = route_edges(new_routes)
    if not old_e and not new_e:
        return 0.0
    return 1.0 - len(old_e & new_e) / max(1, len(old_e | new_e))


def diversity_bin(diversity):
    if diversity < 0.08:
        return 0
    if diversity < 0.22:
        return 1
    return 2


def stagnation_bin(stagnation_steps):
    b1, b2 = config.ALNS_Q_CONFIG.get("stagnation_bins", (400, 2500))
    if stagnation_steps <= b1:
        return 0
    if stagnation_steps <= b2:
        return 1
    return 2


def compute_state(stagnation_steps, old_routes, new_routes):
    return stagnation_bin(stagnation_steps) * 3 + diversity_bin(edge_diversity(old_routes, new_routes))


def choose_destroy_q(n_debris):
    q_min = max(2, int(round(config.DESTROY_Q_MIN_RATIO * n_debris)), getattr(config, "DESTROY_Q_MIN_ABS", 5))
    q_max = max(q_min, int(round(config.DESTROY_Q_MAX_RATIO * n_debris)))
    q_max = min(q_max, getattr(config, "DESTROY_Q_MAX_ABS", 9), n_debris)
    q_max = max(q_min, q_max)
    return random.randint(q_min, q_max)


def curated_actions():
    return [
        ("random+regret", random_removal, regret_insert),
        ("shaw+regret", shaw_removal, regret_insert),
        ("route+struct_regret3", route_removal, structural_regret3_insert),
        ("load_balanced+smart_regret", load_balanced_removal, smart_regret_insert),
        ("temporal_outlier+temporal_corridor", temporal_outlier_removal, temporal_corridor_regret),
        ("tw_conflict+temporal_corridor", time_window_conflict_removal, temporal_corridor_regret),
        ("bad_edge+regret3", bad_edge_removal, regret3_insert),
        ("neighbor_graph+regret3", neighbor_graph_removal, regret3_insert),
        ("boundary+struct_regret3", boundary_removal, structural_regret3_insert),
        ("fuel_marginal+fuel_regret", fuel_marginal_removal, fuel_regret_insert),
    ]
