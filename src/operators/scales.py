from __future__ import annotations

from statistics import mean

import config


def get_operator_scales(dataset, old_cost=None):
    fleets = list(getattr(dataset, "fleets", []))
    debris = list(getattr(dataset, "debris_indices", []))

    avg_labor = mean(f["labor_cost_per_hour"] for f in fleets) if fleets else 1.0
    avg_capacity = mean(f["capacity_tons"] for f in fleets) if fleets else 1.0
    avg_weight = mean(dataset.weights[n] for n in debris) if debris else 1.0
    avg_service = mean(dataset.service_times[n] for n in debris) if debris else 0.0
    avg_tw_width = mean(dataset.tw_end[n] - dataset.tw_start[n] for n in debris) if debris else 1.0
    base_cost = max(old_cost or 1.0, 1.0)

    return {
        "fuel_cost_per_liter": config.FUEL_COST_PER_LITER,
        "avg_labor": avg_labor,
        "avg_capacity": avg_capacity,
        "avg_weight": avg_weight,
        "avg_service": avg_service,
        "avg_tw_width": avg_tw_width,
        "base_cost": base_cost,
        "load_risk_weight": 0.05 * base_cost,
        "slack_risk_weight": 2.0 * avg_labor,
        "same_route_penalty": 0.018 * base_cost,
        "edge_rebuild_penalty": 0.008 * base_cost,
        "temporal_penalty_weight": 0.004 * base_cost,
    }

