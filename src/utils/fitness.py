'''import math
import numpy as np
from scipy.optimize import linear_sum_assignment

import config
from data_loader import MarineDataset


BIG_M = config.INFEASIBLE_PENALTY


# =========================
# penalty weights
# =========================

TW_PENALTY = 2000
CAPACITY_PENALTY = 1500
FUEL_PENALTY = 1000


# =========================
# travel time
# =========================

def _travel_time_hours(d, v):

    if v <= 0:
        return math.inf

    return d / v



# =========================
# simulate route
# =========================

def _simulate_route_for_vessel(

    route,
    fleet_cfg,
    ds

):

    speed = fleet_cfg["speed_kmh"]

    L = fleet_cfg["light_displacement_tons"]

    capacity = fleet_cfg["capacity_tons"]

    fuel_limit = fleet_cfg["fuel_tank_liters"]

    beta = config.FUEL_CONSUMPTION_RATE


    time = 0
    load = 0
    fuel = 0

    penalty = 0

    prev = "depot"


    for p in route:

        # distance
        if prev == "depot":

            dist = ds.dist_depot_to_point(p)

        else:

            dist = ds.dist_point_to_point(prev, p)


        travel_time = _travel_time_hours(

            dist,
            speed

        )


        arrival = time + travel_time


        tw_s = ds.tw_start[p]
        tw_e = ds.tw_end[p]


        # time window penalty
        if arrival > tw_e:

            late = arrival - tw_e

            penalty += TW_PENALTY * late


        arrival = max(arrival, tw_s)


        service = ds.service_times[p]


        new_load = load + ds.weights[p]


        # capacity penalty
        if new_load > capacity:

            overload = new_load - capacity

            penalty += CAPACITY_PENALTY * overload


        # fuel consumption
        fuel_leg = beta * dist * (L + load)

        fuel += fuel_leg


        time = arrival + service

        load = new_load

        prev = p


    # return depot
    if route:

        last = route[-1]

        dist_back = ds.dist_point_to_depot(last)

        fuel_back = beta * dist_back * (L + load)

        fuel += fuel_back


        time += _travel_time_hours(

            dist_back,
            speed

        )


    # fuel penalty
    if fuel > fuel_limit:

        extra_fuel = fuel - fuel_limit

        penalty += FUEL_PENALTY * extra_fuel


    # cost components

    fuel_cost = (

        config.FUEL_COST_PER_LITER * fuel

    )


    labor_cost = (

        fleet_cfg["labor_cost_per_hour"] * time

    )


    fixed_cost = (

        fleet_cfg["daily_rental_cost"]

        + fleet_cfg["daily_insurance_cost"]

    )


    total_cost = (

        fuel_cost

        + labor_cost

        + fixed_cost

        + penalty

    )


    return total_cost



# =========================
# Hungarian assignment
# =========================

def marine_fitness_routes(

    routes,
    ds: MarineDataset

):

    routes = [

        r for r in routes

        if len(r) > 0

    ]


    n_routes = len(routes)

    n_fleets = len(ds.fleets)


    # nếu nhiều route hơn fleet → penalty nhẹ
    if n_routes > n_fleets:

        return BIG_M * 0.2, None


    # cost matrix

    C = np.full(

        (n_routes, n_fleets),

        BIG_M

    )


    for i, route in enumerate(routes):

        for j, fleet in enumerate(ds.fleets):

            C[i, j] = _simulate_route_for_vessel(

                route,
                fleet,
                ds

            )


    # Hungarian

    rows, cols = linear_sum_assignment(C)


    total_cost = 0

    chosen_fleets = []


    for r, c in zip(rows, cols):

        cost = C[r, c]


        total_cost += cost


        chosen_fleets.append(

            ds.fleets[c]["id"]

        )


    return total_cost, chosen_fleets'''
import math
from copy import deepcopy

import config
from src.utils.data_loader import MarineDataset


BIG_M = config.INFEASIBLE_PENALTY


# =========================
# penalty weights
# =========================

TW_PENALTY = 3000
CAPACITY_PENALTY = 2000
FUEL_PENALTY = 1000


# =========================
# travel time
# =========================

def _travel_time_hours(distance_km, speed_kmh):
    if speed_kmh <= 0:
        return math.inf

    return distance_km / speed_kmh


# =========================
# simulate route cost
# (soft constraints for search)
# =========================

def _simulate_route_for_vessel(route, fleet_cfg, ds):
    speed = fleet_cfg["speed_kmh"]
    light_displacement = fleet_cfg["light_displacement_tons"]
    capacity = fleet_cfg["capacity_tons"]
    fuel_limit = fleet_cfg["fuel_tank_liters"]
    beta = config.FUEL_CONSUMPTION_RATE

    time = 0.0
    load = 0.0
    fuel = 0.0
    penalty = 0.0
    prev = "depot"

    for point in route:
        if prev == "depot":
            dist = ds.dist_depot_to_point(point)
        else:
            dist = ds.dist_point_to_point(prev, point)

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
    labor_cost = fleet_cfg["labor_cost_per_hour"] * time
    fixed_cost = (
        fleet_cfg["daily_rental_cost"]
        + fleet_cfg["daily_insurance_cost"]
    )

    return fuel_cost + labor_cost + fixed_cost + penalty


# =========================
# fitness
# (route i uses fleet i)
# =========================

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

        fleet = ds.fleets[i]
        total_cost += _simulate_route_for_vessel(route, fleet, ds)

    return total_cost


# =========================
# HARD feasibility check
# đảm bảo nghiệm cuối hợp lệ
# =========================

def is_route_feasible(route, fleet_cfg, ds):
    speed = fleet_cfg["speed_kmh"]
    if speed <= 0:
        return False

    light_displacement = fleet_cfg["light_displacement_tons"]
    capacity = fleet_cfg["capacity_tons"]
    fuel_limit = fleet_cfg["fuel_tank_liters"]
    beta = config.FUEL_CONSUMPTION_RATE

    time = 0.0
    load = 0.0
    fuel = 0.0
    prev = "depot"

    for point in route:
        if prev == "depot":
            dist = ds.dist_depot_to_point(point)
        else:
            dist = ds.dist_point_to_point(prev, point)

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

        fleet = ds.fleets[i]
        if not is_route_feasible(route, fleet, ds):
            return False

    if len(seen_nodes) != len(expected_nodes):
        return False

    if len(set(seen_nodes)) != len(seen_nodes):
        return False

    if set(seen_nodes) != expected_nodes:
        return False

    return True


# =========================
# update best solution
# đảm bảo nghiệm cuối KHÔNG vi phạm
# =========================

def update_best_solution(routes, ds, best_routes, best_cost):
    cost = marine_fitness_routes(routes, ds)

    if solution_is_feasible(routes, ds) and cost < best_cost:
        return deepcopy(routes), cost

    return best_routes, best_cost


def route_constraint_report(routes, ds: MarineDataset):
    total_debris = 0.0
    vessel_reports = []
    seen_nodes = []
    duplicate_nodes = []
    missing_nodes = []
    extra_nodes = []

    for i, route in enumerate(routes):
        fleet = ds.fleets[i] if i < len(ds.fleets) else None
        capacity = fleet["capacity_tons"] if fleet is not None else 0.0
        speed = fleet["speed_kmh"] if fleet is not None else 0.0

        load = 0.0
        time = 0.0
        total_tw_violation = 0.0
        slack_values = []
        prev = "depot"

        for point in route:
            seen_nodes.append(point)
            if prev == "depot":
                dist = ds.dist_depot_to_point(point)
            else:
                dist = ds.dist_point_to_point(prev, point)

            arrival = time + _travel_time_hours(dist, speed)
            tw_start = ds.tw_start[point]
            tw_end = ds.tw_end[point]

            total_tw_violation += max(0.0, arrival - tw_end)

            arrival = max(arrival, tw_start)
            slack_values.append(tw_end - arrival)
            time = arrival + ds.service_times[point]
            load += ds.weights[point]
            prev = point

        if route:
            time += _travel_time_hours(
                ds.dist_point_to_depot(route[-1]),
                speed
            )

        avg_slack = sum(slack_values) / len(slack_values) if slack_values else 0.0
        total_debris += load

        vessel_reports.append({
            "vessel_index": i + 1,
            "load": load,
            "capacity": capacity,
            "capacity_utilization_pct": (100.0 * load / capacity) if capacity > 0 else math.inf,
            "route_time": time,
            "time_window_violation": total_tw_violation,
            "avg_tw_slack": avg_slack,
            "service_points": len(route),
        })

    expected_nodes = set(ds.debris_indices)
    seen_set = set()
    duplicate_set = set()

    for point in seen_nodes:
        if point in seen_set:
            duplicate_set.add(point)
        else:
            seen_set.add(point)

    duplicate_nodes = sorted(duplicate_set)
    missing_nodes = sorted(expected_nodes - seen_set)
    extra_nodes = sorted(seen_set - expected_nodes)

    return {
        "total_debris": total_debris,
        "vessels": vessel_reports,
        "duplicate_nodes": duplicate_nodes,
        "missing_nodes": missing_nodes,
        "extra_nodes": extra_nodes,
    }
