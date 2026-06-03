import math
from copy import deepcopy

import config
from src.utils.data_loader import MarineDataset


BIG_M = config.INFEASIBLE_PENALTY
TW_PENALTY = 3000
CAPACITY_PENALTY = 2000
FUEL_PENALTY = 150


def reset_route_caches(ds):
    """Reset per-run route caches so each solver receives the same conditions."""
    ds._route_fitness_cache = {}
    ds._route_report_cache = {}


def _route_cache(ds, attribute):
    cache = getattr(ds, attribute, None)
    if cache is None:
        cache = {}
        setattr(ds, attribute, cache)
    max_entries = int(getattr(config, "ROUTE_CACHE_MAX_ENTRIES", 100000))
    if max_entries > 0 and len(cache) >= max_entries:
        cache.clear()
    return cache


def _travel_time_hours(distance_km, speed_kmh):
    if speed_kmh <= 0:
        return math.inf
    return distance_km / speed_kmh


def _simulate_route_for_vessel(route, fleet_cfg, ds):
    speed = fleet_cfg["speed_kmh"]
    light_displacement = fleet_cfg["light_displacement_tons"]
    capacity = fleet_cfg["capacity_tons"]
    fuel_limit = fleet_cfg["fuel_tank_liters"]
    beta = config.FUEL_CONSUMPTION_RATE

    start_time = float(getattr(config, "WORK_START_TIME", 8.0))
    time = start_time
    load = 0.0
    fuel = 0.0
    penalty = 0.0
    prev = "depot"

    for point in route:
        dist = ds.dist_depot_to_point(point) if prev == "depot" else ds.dist_point_to_point(prev, point)
        travel_time = _travel_time_hours(dist, speed)
        arrival = time + travel_time

        tw_start = ds.tw_start[point]
        tw_end = ds.tw_end[point]
        if arrival > tw_end:
            penalty += TW_PENALTY * (arrival - tw_end)
        arrival = max(arrival, tw_start)

        new_load = load + ds.weights[point]
        if new_load > capacity:
            penalty += CAPACITY_PENALTY * (new_load - capacity)

        fuel += beta * dist * (light_displacement + load)
        time = arrival + ds.service_times[point]
        load = new_load
        prev = point

    if route:
        dist_back = ds.dist_point_to_depot(route[-1])
        fuel += beta * dist_back * (light_displacement + load)
        time += _travel_time_hours(dist_back, speed)

    if fuel > fuel_limit:
        penalty += FUEL_PENALTY * (fuel - fuel_limit)

    fuel_cost = config.FUEL_COST_PER_LITER * fuel
    route_duration = max(0.0, time - start_time) if route else 0.0
    labor_cost = fleet_cfg["labor_cost_per_hour"] * route_duration
    fixed_cost = (
        fleet_cfg["rental_cost_per_used_vessel"]
        + fleet_cfg["insurance_cost_per_used_vessel"]
    )
    return fuel_cost + labor_cost + fixed_cost + penalty


def marine_fitness_routes(routes, ds: MarineDataset):
    if not ds.fleets:
        return BIG_M
    non_empty_routes = [route for route in routes if route]
    if len(non_empty_routes) > len(ds.fleets):
        return BIG_M

    total_cost = 0.0
    for i, route in enumerate(routes):
        if not route:
            continue
        total_cost += marine_route_fitness(route, i, ds)
    return total_cost


def marine_route_fitness(route, route_idx, ds: MarineDataset):
    """Cost of one route, using the exact same penalties as full fitness."""
    if not route:
        return 0.0
    if route_idx >= len(ds.fleets):
        return BIG_M
    key = (route_idx, tuple(route))
    cache = _route_cache(ds, "_route_fitness_cache")
    if key not in cache:
        cache[key] = _simulate_route_for_vessel(route, ds.fleets[route_idx], ds)
    return cache[key]


def marine_route_report(route, route_idx, ds: MarineDataset):
    """Per-route metrics that can be cached safely by callers.

    The fields intentionally mirror route_constraint_report while adding fuel,
    route_cost, and feasibility flags. Cost uses marine_route_fitness, so all
    penalties stay identical to full solution evaluation.
    """
    key = (route_idx, tuple(route))
    cache = _route_cache(ds, "_route_report_cache")
    if key in cache:
        return dict(cache[key])

    if route and route_idx >= len(ds.fleets):
        return {
            "vessel_index": route_idx + 1,
            "load": sum(ds.weights[point] for point in route),
            "capacity": 0.0,
            "capacity_utilization_pct": math.inf,
            "route_time": math.inf,
            "route_duration": math.inf,
            "time_window_violation": math.inf,
            "avg_tw_slack": -math.inf,
            "service_points": len(route),
            "fuel": math.inf,
            "fuel_limit": 0.0,
            "capacity_violation": math.inf,
            "fuel_violation": math.inf,
            "route_cost": BIG_M,
            "feasible": False,
        }

    fleet = ds.fleets[route_idx] if route_idx < len(ds.fleets) else None
    capacity = fleet["capacity_tons"] if fleet is not None else 0.0
    speed = fleet["speed_kmh"] if fleet is not None else 0.0
    light_displacement = fleet["light_displacement_tons"] if fleet is not None else 0.0
    fuel_limit = fleet["fuel_tank_liters"] if fleet is not None else 0.0
    beta = config.FUEL_CONSUMPTION_RATE

    load = 0.0
    fuel = 0.0
    start_time = float(getattr(config, "WORK_START_TIME", 8.0))
    time = start_time
    total_tw_violation = 0.0
    penalty = 0.0
    slack_values = []
    prev = "depot"

    for point in route:
        dist = ds.dist_depot_to_point(point) if prev == "depot" else ds.dist_point_to_point(prev, point)
        arrival = time + _travel_time_hours(dist, speed)
        tw_start = ds.tw_start[point]
        tw_end = ds.tw_end[point]
        lateness = max(0.0, arrival - tw_end)
        total_tw_violation += lateness
        penalty += TW_PENALTY * lateness
        arrival = max(arrival, tw_start)
        slack_values.append(tw_end - arrival)
        new_load = load + ds.weights[point]
        if new_load > capacity:
            penalty += CAPACITY_PENALTY * (new_load - capacity)
        fuel += beta * dist * (light_displacement + load)
        time = arrival + ds.service_times[point]
        load = new_load
        prev = point

    if route:
        dist_back = ds.dist_point_to_depot(route[-1])
        fuel += beta * dist_back * (light_displacement + load)
        time += _travel_time_hours(dist_back, speed)

    capacity_violation = max(0.0, load - capacity) if capacity > 0 else (load if route else 0.0)
    fuel_violation = max(0.0, fuel - fuel_limit) if fuel_limit > 0 else (fuel if route else 0.0)
    if fuel_violation > 0:
        penalty += FUEL_PENALTY * fuel_violation
    avg_slack = sum(slack_values) / len(slack_values) if slack_values else 0.0
    fuel_cost = config.FUEL_COST_PER_LITER * fuel
    route_duration = max(0.0, time - start_time) if route else 0.0
    labor_cost = fleet["labor_cost_per_hour"] * route_duration if fleet is not None else 0.0
    fixed_cost = (
        fleet["rental_cost_per_used_vessel"]
        + fleet["insurance_cost_per_used_vessel"]
        if fleet is not None and route
        else 0.0
    )
    route_cost = fuel_cost + labor_cost + fixed_cost + penalty if route else 0.0
    feasible = (
        route_idx < len(ds.fleets)
        and total_tw_violation <= 1e-9
        and capacity_violation <= 1e-9
        and fuel_violation <= 1e-9
    )

    report = {
        "vessel_index": route_idx + 1,
        "load": load,
        "capacity": capacity,
        "capacity_utilization_pct": (100.0 * load / capacity) if capacity > 0 else math.inf,
        "route_time": time,
        "route_duration": route_duration,
        "time_window_violation": total_tw_violation,
        "avg_tw_slack": avg_slack,
        "service_points": len(route),
        "fuel": fuel,
        "fuel_limit": fuel_limit,
        "capacity_violation": capacity_violation,
        "fuel_violation": fuel_violation,
        "route_cost": route_cost,
        "feasible": feasible,
    }
    cache[key] = report
    return dict(report)


def is_route_feasible(route, fleet_cfg, ds):
    speed = fleet_cfg["speed_kmh"]
    if speed <= 0:
        return False

    light_displacement = fleet_cfg["light_displacement_tons"]
    capacity = fleet_cfg["capacity_tons"]
    fuel_limit = fleet_cfg["fuel_tank_liters"]
    beta = config.FUEL_CONSUMPTION_RATE

    time = float(getattr(config, "WORK_START_TIME", 8.0))
    load = 0.0
    fuel = 0.0
    prev = "depot"

    for point in route:
        dist = ds.dist_depot_to_point(point) if prev == "depot" else ds.dist_point_to_point(prev, point)
        arrival = time + _travel_time_hours(dist, speed)
        if arrival > ds.tw_end[point]:
            return False

        arrival = max(arrival, ds.tw_start[point])
        new_load = load + ds.weights[point]
        if new_load > capacity:
            return False

        fuel += beta * dist * (light_displacement + load)
        if fuel > fuel_limit:
            return False

        time = arrival + ds.service_times[point]
        load = new_load
        prev = point

    if route:
        dist_back = ds.dist_point_to_depot(route[-1])
        fuel += beta * dist_back * (light_displacement + load)
        if fuel > fuel_limit:
            return False

    return True


def solution_is_feasible(routes, ds):
    non_empty_routes = [route for route in routes if route]
    if len(non_empty_routes) > len(ds.fleets):
        return False

    expected_nodes = set(ds.debris_indices)
    seen_nodes = []

    for i, route in enumerate(routes):
        if not route:
            continue
        if i >= len(ds.fleets):
            return False
        for point in route:
            if point not in expected_nodes:
                return False
        seen_nodes.extend(route)
        if not is_route_feasible(route, ds.fleets[i], ds):
            return False

    return len(seen_nodes) == len(expected_nodes) and len(set(seen_nodes)) == len(expected_nodes) and set(seen_nodes) == expected_nodes


def update_best_solution(routes, ds, best_routes, best_cost):
    cost = marine_fitness_routes(routes, ds)
    if solution_is_feasible(routes, ds) and cost < best_cost:
        return deepcopy(routes), cost
    return best_routes, best_cost


def route_constraint_report(routes, ds: MarineDataset):
    total_debris = 0.0
    vessel_reports = []
    seen_nodes = []

    for i, route in enumerate(routes):
        seen_nodes.extend(route)
        report = marine_route_report(route, i, ds)
        total_debris += report["load"]
        vessel_reports.append(report)

    expected_nodes = set(ds.debris_indices)
    seen_set = set()
    duplicate_set = set()
    for point in seen_nodes:
        if point in seen_set:
            duplicate_set.add(point)
        else:
            seen_set.add(point)

    return {
        "total_debris": total_debris,
        "vessels": vessel_reports,
        "duplicate_nodes": sorted(duplicate_set),
        "missing_nodes": sorted(expected_nodes - seen_set),
        "extra_nodes": sorted(seen_set - expected_nodes),
    }
