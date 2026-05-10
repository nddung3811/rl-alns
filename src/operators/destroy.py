import math
import random
import config

from .repair import _estimate_route_fuel


def all_nodes(solution):
    nodes = []

    for route in solution.routes:
        nodes.extend(route)

    return nodes


def remove_node(solution, node):
    for route in solution.routes:
        if node in route:
            route.remove(node)
            break


def _resolve_remove_count(route, q):
    if not route:
        return 0

    if isinstance(q, float) and q <= 1.0:
        return min(len(route), max(1, int(math.ceil(q * len(route)))))

    return min(len(route), max(1, int(q)))


def random_removal(solution, q):
    removed = []
    nodes = all_nodes(solution)

    q = min(q, len(nodes))
    selected = random.sample(nodes, q)

    for node in selected:
        remove_node(solution, node)
        removed.append(node)

    return removed


def route_removal(solution):
    if not solution.routes:
        return []

    non_empty_indices = [
        idx for idx, route in enumerate(solution.routes)
        if route
    ]
    if not non_empty_indices:
        return []

    route_idx = random.choice(non_empty_indices)
    route = solution.routes[route_idx]
    removed = route[:]
    solution.routes[route_idx] = []
    return removed


def worst_removal(solution, dataset, evaluate, q):
    removed = []
    q = min(q, len(all_nodes(solution)))

    for _ in range(q):
        base_cost = solution.cost
        worst_node = None
        worst_gain = -math.inf

        for node in all_nodes(solution):
            temp = solution.copy()
            remove_node(temp, node)
            evaluate(temp, dataset)
            gain = base_cost - temp.cost

            if gain > worst_gain:
                worst_gain = gain
                worst_node = node

        if worst_node is None:
            break

        remove_node(solution, worst_node)
        removed.append(worst_node)

    return removed


def build_relatedness_matrix(dataset):
    n = dataset.n_points
    matrix = [[0.0] * n for _ in range(n)]
    debris = list(getattr(dataset, "debris_indices", list(range(1, n))))

    max_dist = 0.0
    max_tw = 0.0
    max_demand = 0.0

    for i in debris:
        for j in debris:
            if i == j:
                continue

            dist = dataset.dist_point_to_point(i, j)
            max_dist = max(max_dist, dist)
            max_tw = max(max_tw, abs(dataset.tw_start[i] - dataset.tw_start[j]))
            max_demand = max(max_demand, abs(dataset.weights[i] - dataset.weights[j]))

    for i in debris:
        for j in debris:
            if i == j:
                continue

            dist = dataset.dist_point_to_point(i, j) / (max_dist + 1e-9)
            tw = abs(dataset.tw_start[i] - dataset.tw_start[j]) / (max_tw + 1e-9)
            demand = abs(dataset.weights[i] - dataset.weights[j]) / (max_demand + 1e-9)

            matrix[i][j] = 1.0 * dist + 0.6 * tw + 0.4 * demand

    return matrix


def shaw_removal(solution, dataset, q, relatedness_matrix, randomness=3):
    nodes = all_nodes(solution)
    if not nodes:
        return []

    q = min(q, len(nodes))
    seed = random.choice(nodes)
    removed = [seed]
    remove_node(solution, seed)

    while len(removed) < q:
        candidates = all_nodes(solution)
        if not candidates:
            break

        scores = []

        for node in candidates:
            rel = min(
                relatedness_matrix[node][removed_node]
                for removed_node in removed
            )
            scores.append((node, rel))

        scores.sort(key=lambda x: x[1])
        k = min(randomness, len(scores))
        chosen = random.choice(scores[:k])[0]

        remove_node(solution, chosen)
        removed.append(chosen)

    return removed


def load_balanced_removal(solution, dataset, q):
    routes = solution.routes
    if not routes:
        return []

    route_loads = [
        sum(dataset.weights[node] for node in route)
        for route in routes
    ]

    route_idx = max(range(len(routes)), key=lambda i: route_loads[i])
    route = routes[route_idx]
    k = _resolve_remove_count(route, q)
    if k == 0:
        return []

    removed = sorted(
        route,
        key=lambda node: dataset.weights[node],
        reverse=True
    )[:k]

    routes[route_idx] = [node for node in route if node not in removed]
    return removed


def distance_removal(solution, dataset, q):
    routes = solution.routes
    if not routes:
        return []

    route_idx = random.randrange(len(routes))
    route = routes[route_idx]
    k = _resolve_remove_count(route, q)
    if k == 0:
        return []

    def node_score(node):
        if len(route) <= 1:
            return 0.0

        return sum(
            dataset.dist_point_to_point(node, other)
            for other in route
            if other != node
        )

    removed = sorted(route, key=node_score, reverse=True)[:k]
    routes[route_idx] = [node for node in route if node not in removed]
    return removed


def time_window_conflict_removal(solution, dataset, q):
    scored_nodes = []

    for route_idx, route in enumerate(solution.routes):
        if not route:
            continue

        fleet = dataset.fleets[min(route_idx, len(dataset.fleets) - 1)]
        speed = max(fleet["speed_kmh"], 1e-9)

        time = float(getattr(config, "WORK_START_TIME", 8.0))
        prev = "depot"

        for node in route:
            if prev == "depot":
                dist = dataset.dist_depot_to_point(node)
            else:
                dist = dataset.dist_point_to_point(prev, node)

            arrival = time + dist / speed
            tw_start = dataset.tw_start[node]
            tw_end = dataset.tw_end[node]

            lateness = max(0.0, arrival - tw_end)
            effective_arrival = max(arrival, tw_start)
            slack = tw_end - effective_arrival
            score = 8.0 * lateness - slack

            scored_nodes.append((node, score))

            time = effective_arrival + dataset.service_times[node]
            prev = node

    if not scored_nodes:
        return []

    q = min(int(q), len(scored_nodes))
    scored_nodes.sort(key=lambda x: x[1], reverse=True)
    removed = [node for node, _ in scored_nodes[:q]]

    for node in removed:
        remove_node(solution, node)

    return removed


def boundary_removal(solution, dataset, q):
    nodes_by_route = [set(route) for route in solution.routes]
    scored = []
    for route_idx, route in enumerate(solution.routes):
        if not route:
            continue
        other_nodes = set()
        for rj, nodes in enumerate(nodes_by_route):
            if rj != route_idx:
                other_nodes.update(nodes)
        if not other_nodes:
            continue
        for node in route:
            min_dist = min(dataset.dist_point_to_point(node, other) for other in other_nodes)
            boundary_score = 1.0 / (min_dist + 1e-6)
            scored.append((node, boundary_score))
    if not scored:
        return []
    k = min(max(1, int(q)), len(scored))
    scored.sort(key=lambda x: x[1], reverse=True)
    removed = [node for node, _ in scored[:k]]
    for node in removed:
        remove_node(solution, node)
    return removed


def fuel_marginal_removal(solution, dataset, evaluate, q):
    total_nodes = len(all_nodes(solution))
    n_remove = min(max(1, int(q)), total_nodes)
    if n_remove <= 0:
        return []
    removed = []
    for _ in range(n_remove):
        best_node = None
        best_gain = -math.inf
        for ri, route in enumerate(solution.routes):
            if not route:
                continue
            before = _estimate_route_fuel(route, ri, dataset)
            for node in route:
                new_route = [x for x in route if x != node]
                after = _estimate_route_fuel(new_route, ri, dataset)
                gain = before - after
                if gain > best_gain:
                    best_gain = gain
                    best_node = node
        if best_node is None:
            break
        remove_node(solution, best_node)
        evaluate(solution, dataset)
        removed.append(best_node)
    return removed


def bad_edge_removal(solution, dataset, q):
    edge_scores = []

    for route in solution.routes:
        if not route:
            continue

        if len(route) == 1:
            node = route[0]
            score = (
                dataset.dist_depot_to_point(node)
                + dataset.dist_point_to_depot(node)
            )
            edge_scores.append((node, score))
            continue

        for idx, node in enumerate(route):
            prev_node = "depot" if idx == 0 else route[idx - 1]
            next_node = "depot" if idx == len(route) - 1 else route[idx + 1]

            if prev_node == "depot":
                in_dist = dataset.dist_depot_to_point(node)
            else:
                in_dist = dataset.dist_point_to_point(prev_node, node)

            if next_node == "depot":
                out_dist = dataset.dist_point_to_depot(node)
            else:
                out_dist = dataset.dist_point_to_point(node, next_node)

            edge_scores.append((node, in_dist + out_dist))

    if not edge_scores:
        return []

    q = min(int(q), len(edge_scores))
    edge_scores.sort(key=lambda x: x[1], reverse=True)
    removed = []

    for node, _ in edge_scores:
        if node not in removed:
            removed.append(node)
        if len(removed) >= q:
            break

    for node in removed:
        remove_node(solution, node)

    return removed


def update_neighbor_graph(graph, solution, cost):
    for route in solution.routes:
        if not route:
            continue
        prev = 0
        for node in route:
            if cost < graph[prev, node]:
                graph[prev, node] = cost
            prev = node
        if cost < graph[prev, 0]:
            graph[prev, 0] = cost


def neighbor_graph_removal(solution, dataset, graph, q, best_cost):
    scored_nodes = []
    penalty = 2.0 * best_cost if (best_cost and math.isfinite(best_cost) and best_cost > 0) else 10000.0

    for route in solution.routes:
        if not route:
            continue
            
        for idx, node in enumerate(route):
            prev_node = route[idx - 1] if idx > 0 else "depot"
            next_node = route[idx + 1] if idx < len(route) - 1 else "depot"
            
            # Convert "depot" to graph index 0
            prev_idx = prev_node if prev_node != "depot" else 0
            next_idx = next_node if next_node != "depot" else 0

            in_edge = graph[prev_idx, node]
            out_edge = graph[node, next_idx]

            if not math.isfinite(in_edge):
                in_dist = dataset.dist_depot_to_point(node) if prev_node == "depot" else dataset.dist_point_to_point(prev_node, node)
                in_edge = penalty + in_dist
                
            if not math.isfinite(out_edge):
                out_dist = dataset.dist_point_to_depot(node) if next_node == "depot" else dataset.dist_point_to_point(node, next_node)
                out_edge = penalty + out_dist

            denom = best_cost if (best_cost and math.isfinite(best_cost) and best_cost > 0) else 1.0
            score = (in_edge + out_edge) / denom
            scored_nodes.append((node, score))

    if not scored_nodes:
        return []

    q = min(int(q), len(scored_nodes))
    scored_nodes.sort(key=lambda x: x[1], reverse=True)
    removed = [node for node, _ in scored_nodes[:q]]

    for node in removed:
        remove_node(solution, node)

    return removed


def temporal_outlier_removal(solution, dataset, q):
    """
    Remove nodes that are temporal outliers relative to their route's center.
    Also prioritizes boundary nodes and shorter routes.
    """
    nodes = all_nodes(solution)
    if not nodes:
        return []

    # Map nodes to their routes
    node_to_route_idx = {}
    for ri, route in enumerate(solution.routes):
        for node in route:
            node_to_route_idx[node] = ri

    # Calculate route centers (mean of node centers)
    route_centers = {}
    for ri, route in enumerate(solution.routes):
        if not route:
            continue
        centers = [(dataset.tw_start[node] + dataset.tw_end[node]) / 2 for node in route]
        route_centers[ri] = sum(centers) / len(centers)

    scored_nodes = []
    for node in nodes:
        ri = node_to_route_idx.get(node)
        if ri is None: continue
        
        node_center = (dataset.tw_start[node] + dataset.tw_end[node]) / 2
        route_center = route_centers.get(ri, node_center)
        
        # Score calculation: |node_center - route_center| + 5.0 / len(route)
        route_len = len(solution.routes[ri])
        score = 2.0*abs(node_center - route_center) + 15.0 / max(1, route_len)
        scored_nodes.append((node, score))

    if not scored_nodes:
        return []

    # Handle q as fraction or int
    n_remove = q
    if isinstance(q, float) and q <= 1.0:
        n_remove = max(1, int(q * len(nodes)))
    else:
        n_remove = int(q)
    
    n_remove = min(n_remove, len(nodes))

    scored_nodes.sort(key=lambda x: x[1], reverse=True)
    removed = [node for node, _ in scored_nodes[:n_remove]]

    for node in removed:
        remove_node(solution, node)

    return removed


def distance_cluster_removal(solution, dataset, q):
    """
    Pick a seed node and remove its q-1 nearest neighbors.
    """
    nodes = all_nodes(solution)
    if not nodes:
        return []

    q = min(int(q), len(nodes))
    seed = random.choice(nodes)

    # Calculate distances to seed
    node_distances = []
    for node in nodes:
        dist = dataset.dist_point_to_point(seed, node)
        node_distances.append((node, dist))

    # Sort by distance and pick q closest
    node_distances.sort(key=lambda x: x[1])
    removed = [node for node, _ in node_distances[:q]]

    for node in removed:
        remove_node(solution, node)

    return removed
