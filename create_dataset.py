import pandas as pd
import numpy as np
from math import sin, cos, sqrt, atan2, radians
import config
import os

np.random.seed(42)

N_DEBRIS = 100
DISTRIBUTION = "exponential"  # kept for single-run compatibility
DEBRIS_SIZES = [50, 100, 200]
DISTRIBUTIONS = [ "clustered_outliers", "heterogeneous", "normal"]#"uniform",, , "exponential"
SERVICE_TIME_RANGE = (0.5, 1.5)
GENERATE_ALL_VARIANTS = True
TARGET_DEBRIS_SIZE = 50
TARGET_DISTRIBUTION = "normal"
MAPS_PER_VARIANT =10

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return config.R * c

def _km_to_latlon_offset(lat0, dx_km, dy_km):
    dlat = dy_km / 111.32
    dlon = dx_km / (111.32 * cos(radians(lat0)))
    return dlat, dlon

def _safe_radius_km(speed_kmh, work_start, work_end, worst_service_h, safety=0.60):
    day_h = max(1.0, work_end - work_start)
    budget = max(1.0, day_h - worst_service_h)
    r = 0.5 * speed_kmh * budget * safety
    return float(np.clip(r, 5.0, 120.0))


def _safe_total_load_target(total_capacity, fleet_capacities, load_factor, spare_vessel_ratio=1.0):
    target_total = float(load_factor * total_capacity)

    if fleet_capacities:
        sorted_caps = sorted(float(c) for c in fleet_capacities)
        if len(sorted_caps) > 1 and spare_vessel_ratio < 1.0:
            target_total = min(
                target_total,
                spare_vessel_ratio * sum(sorted_caps[1:])
            )

    return target_total


def scale_weights_by_fleet(
    records,
    total_capacity,
    max_point_capacity,
    load_factor=0.78,
    fleet_capacities=None,
    spare_vessel_ratio=1.0,
):
    weights = np.array([
        r["weight(tons)"]
        for r in records[1:]
    ], dtype=float)

    total_current = float(weights.sum())
    target_total = _safe_total_load_target(
        total_capacity=total_capacity,
        fleet_capacities=fleet_capacities or [],
        load_factor=load_factor,
        spare_vessel_ratio=spare_vessel_ratio,
    )

    if total_current <= 0:
        return records

    scale = target_total / total_current

    for r in records[1:]:
        r["weight(tons)"] = round(
            min(r["weight(tons)"] * scale, max_point_capacity),
            2
        )

    return records

def generate_points_uniform(n, center_lat, center_lon, radius_km):
    points = []
    while len(points) < n:
        angle = np.random.uniform(0, 2 * np.pi)
        r = radius_km * np.sqrt(np.random.uniform(0, 1))
        dx = r * cos(angle)
        dy = r * sin(angle)
        dlat, dlon = _km_to_latlon_offset(center_lat, dx, dy)
        lat = center_lat + dlat
        lon = center_lon + dlon
        points.append((round(lat, 6), round(lon, 6)))
    return points

def generate_points_normal(n, center_lat, center_lon, radius_km):
    sigma = radius_km / 3.0
    points = []
    while len(points) < n:
        dx = np.random.normal(0.0, sigma)
        dy = np.random.normal(0.0, sigma)
        if dx * dx + dy * dy > radius_km * radius_km:
            continue
        dlat, dlon = _km_to_latlon_offset(center_lat, dx, dy)
        lat = center_lat + dlat
        lon = center_lon + dlon
        points.append((round(lat, 6), round(lon, 6)))
    return points

def generate_points_exponential(n, center_lat, center_lon, radius_km):
    points = []
    while len(points) < n:
        d = np.random.exponential(scale=radius_km / 2.0)
        if d > radius_km:
            continue
        ang = np.random.uniform(0, 2 * np.pi)
        dx = d * cos(ang)
        dy = d * sin(ang)
        dlat, dlon = _km_to_latlon_offset(center_lat, dx, dy)
        lat = center_lat + dlat
        lon = center_lon + dlon
        points.append((round(lat, 6), round(lon, 6)))
    return points


def generate_points_clustered_outliers(n, center_lat, center_lon, radius_km):
    cluster_count = 3
    outlier_count = max(2, int(round(0.18 * n)))
    cluster_points = n - outlier_count

    cluster_centers = []
    for _ in range(cluster_count):
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(0.18 * radius_km, 0.55 * radius_km)
        dx = r * cos(angle)
        dy = r * sin(angle)
        cluster_centers.append((dx, dy))

    points = []
    cluster_sigma = radius_km / 10.0

    while len(points) < cluster_points:
        cx, cy = cluster_centers[len(points) % cluster_count]
        dx = np.random.normal(cx, cluster_sigma)
        dy = np.random.normal(cy, cluster_sigma)
        if dx * dx + dy * dy > radius_km * radius_km:
            continue
        dlat, dlon = _km_to_latlon_offset(center_lat, dx, dy)
        points.append((round(center_lat + dlat, 6), round(center_lon + dlon, 6)))

    while len(points) < n:
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(0.72 * radius_km, radius_km)
        dx = r * cos(angle)
        dy = r * sin(angle)
        dlat, dlon = _km_to_latlon_offset(center_lat, dx, dy)
        points.append((round(center_lat + dlat, 6), round(center_lon + dlon, 6)))

    np.random.shuffle(points)
    return points


def generate_points_heterogeneous(n, center_lat, center_lon, radius_km):
    near_count = max(1, int(round(0.45 * n)))
    cluster_count = max(1, int(round(0.35 * n)))
    outlier_count = n - near_count - cluster_count

    points = []
    points.extend(generate_points_normal(near_count, center_lat, center_lon, radius_km * 0.35))

    cluster_centers = []
    for _ in range(2):
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(0.35 * radius_km, 0.65 * radius_km)
        cluster_centers.append((r * cos(angle), r * sin(angle)))

    cluster_sigma = radius_km / 12.0
    while len(points) < near_count + cluster_count:
        cx, cy = cluster_centers[(len(points) - near_count) % len(cluster_centers)]
        dx = np.random.normal(cx, cluster_sigma)
        dy = np.random.normal(cy, cluster_sigma)
        if dx * dx + dy * dy > radius_km * radius_km:
            continue
        dlat, dlon = _km_to_latlon_offset(center_lat, dx, dy)
        points.append((round(center_lat + dlat, 6), round(center_lon + dlon, 6)))

    while len(points) < n:
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(0.68 * radius_km, radius_km)
        dx = r * cos(angle)
        dy = r * sin(angle)
        dlat, dlon = _km_to_latlon_offset(center_lat, dx, dy)
        points.append((round(center_lat + dlat, 6), round(center_lon + dlon, 6)))

    np.random.shuffle(points)
    return points


def _sample_weight(distribution, idx, n_points):
    if distribution == "clustered_outliers":
        if idx < max(2, int(0.18 * n_points)):
            return float(np.random.uniform(4.5, config.WEIGHT_RANGE[1]))
        return float(np.random.uniform(config.WEIGHT_RANGE[0], 5.0))

    if distribution == "heterogeneous":
        ratio = idx / max(1, n_points - 1)
        if ratio < 0.30:
            return float(np.random.uniform(1.0, 3.2))
        if ratio < 0.70:
            return float(np.random.uniform(2.8, 5.8))
        return float(np.random.uniform(5.0, config.WEIGHT_RANGE[1]))

    return float(np.random.uniform(*config.WEIGHT_RANGE))

def _build_time_window(
    eta,
    service_h,
    work_start,
    work_end,
    slack_before=.5,
    slack_after=12.0,
    duration_min=5.0,
    duration_max=9.0,
    buffer_after_service=0.75,
):
    a_low = max(work_start, eta - slack_before)
    a_high = min(work_end - duration_min, eta + slack_after)

    if a_high < a_low:
        a = max(work_start, min(eta, work_end - duration_min))
    else:
        a = float(np.random.uniform(a_low, a_high))

    dur = float(np.random.uniform(duration_min, duration_max))
    b = a + dur

    min_needed = service_h + buffer_after_service
    if b - a < min_needed:
        b = a + min_needed

    if b > work_end:
        b = work_end

    if b - a < min_needed:
        a = max(work_start, b - min_needed)

    return round(a, 1), round(b, 1)


def _directional_eta_bias(lat, lon, depot_lat, depot_lon):
    north = lat >= depot_lat
    east = lon >= depot_lon

    if east and north:
        return 2.2
    if east:
        return 1.4
    if north:
        return 0.7
    return 0.0


def _heterogeneous_window_params(
    dist,
    radius_km,
    weight,
    service,
    lat,
    lon,
    depot_lat,
    depot_lon,
):
    dist_ratio = dist / max(radius_km, 1.0)
    eta_bias = _directional_eta_bias(lat, lon, depot_lat, depot_lon)

    if dist_ratio < 0.30:
        duration_min = 1.2 + 0.9 * service
        duration_max = 2.7 + 1.6 * service
        slack_before = 0.10
        slack_after = 1.55
        buffer_after_service = 0.25
        eta_shift = 0.25 * eta_bias
    elif dist_ratio < 0.70:
        duration_min = 1.7 + 1.1 * service
        duration_max = 3.4 + 2.0 * service
        slack_before = 0.25
        slack_after = 2.35 + 0.14 * max(0.0, weight - 3.5)
        buffer_after_service = 0.40
        eta_shift = 0.65 + 0.55 * eta_bias
    else:
        duration_min = 2.1 + 1.3 * service
        duration_max = 4.4 + 2.4 * service
        slack_before = 0.45
        slack_after = 3.25 + 0.22 * max(0.0, weight - 5.0)
        buffer_after_service = 0.55
        eta_shift = 1.15 + 0.75 * eta_bias

    return {
        "eta_shift": eta_shift,
        "duration_min": duration_min,
        "duration_max": duration_max,
        "slack_before": slack_before,
        "slack_after": slack_after,
        "buffer_after_service": buffer_after_service,
    }


def build_dataset_filename(
    n_debris_points,
    distribution,
    map_index=None,
):
    base_name = f"marine_debris_{n_debris_points}_{distribution}"

    if map_index is not None:
        base_name = f"{base_name}_{map_index:02d}"

    return os.path.join("data", f"{base_name}.csv")


def build_distance_matrix_filename(dataset_filename):
    base_name = os.path.splitext(os.path.basename(dataset_filename))[0].replace("marine_debris_", "")
    return os.path.join(config.DISTANCE_MATRIX_FILE, f"distance_matrix_{base_name}.npy")


def save_distance_matrix(df, dataset_filename):
    coords = list(zip(df["latitude(N)"].astype(float), df["longitude(E)"].astype(float)))
    n_points = len(coords)
    dist_mat = np.zeros((n_points, n_points), dtype=float)

    for i in range(n_points):
        lat_i, lon_i = coords[i]
        for j in range(i + 1, n_points):
            lat_j, lon_j = coords[j]
            dist = haversine_km(lat_i, lon_i, lat_j, lon_j)
            dist_mat[i, j] = dist
            dist_mat[j, i] = dist

    dist_filename = build_distance_matrix_filename(dataset_filename)
    os.makedirs(os.path.dirname(dist_filename), exist_ok=True)
    np.save(dist_filename, dist_mat)
    print(f"Distance matrix saved: {dist_filename}  ({dist_mat.shape[0]}x{dist_mat.shape[1]})")


def generate_dataset_batch(
    n_debris_points,
    distribution,
    n_maps=1,
):
    generated_files = []

    for map_index in range(1, n_maps + 1):
        filename = build_dataset_filename(
            n_debris_points,
            distribution,
            map_index=map_index if n_maps > 1 else None,
        )
        create_marine_debris_dataset(
            n_debris_points,
            distribution=distribution,
            filename=filename
        )
        generated_files.append(filename)

    return generated_files

def create_marine_debris_dataset(n_debris_points, distribution="uniform", filename=None):
    speed_kmh = float(getattr(config, "VESSEL_SPEED_FOR_DATASET", 25.0))
    work_start = float(getattr(config, "WORK_START_TIME", 8.0))
    work_end = float(getattr(config, "WORK_END_TIME", 24.0))

    depot_lat = float(config.DEPOT_LAT)
    depot_lon = float(config.DEPOT_LON)

    worst_service = float(SERVICE_TIME_RANGE[1])
    if distribution == "uniform":
        radius_safety = 0.38
    elif distribution in {"clustered_outliers", "heterogeneous"}:
        radius_safety = 0.52
    else:
        radius_safety = 0.45
    radius_km = _safe_radius_km(
        speed_kmh,
        work_start,
        work_end,
        worst_service,
        safety=radius_safety
    )

    if distribution == "uniform":
        coords = generate_points_uniform(n_debris_points, depot_lat, depot_lon, radius_km)
    elif distribution == "normal":
        coords = generate_points_normal(n_debris_points, depot_lat, depot_lon, radius_km)
    elif distribution == "exponential":
        coords = generate_points_exponential(n_debris_points, depot_lat, depot_lon, radius_km)
    elif distribution == "clustered_outliers":
        coords = generate_points_clustered_outliers(n_debris_points, depot_lat, depot_lon, radius_km)
    elif distribution == "heterogeneous":
        coords = generate_points_heterogeneous(n_debris_points, depot_lat, depot_lon, radius_km)
    else:
        raise ValueError(
            "distribution must be 'uniform', 'normal', 'exponential', "
            "'clustered_outliers' or 'heterogeneous'"
        )

    records = []
    records.append({
        "no.": 1,
        "latitude(N)": depot_lat,
        "longitude(E)": depot_lon,
        "time_windows": "",
        "weight(tons)": 0.0,
        "collection_time(h)": 0.0
    })

    for i, (lat, lon) in enumerate(coords, start=2):
        weight = _sample_weight(distribution, i - 2, n_debris_points)

        records.append({
            "no.": i,
            "latitude(N)": lat,
            "longitude(E)": lon,
            "time_windows": "",
            "weight(tons)": round(weight, 2),
            "collection_time(h)": 0.0
        })

    fleet_cfgs = config.select_fleet_by_debris(n_debris_points)
    total_capacity = sum(f["capacity_tons"] for f in fleet_cfgs)
    max_point_capacity = max(f["capacity_tons"] for f in fleet_cfgs)
    if distribution == "uniform":
        load_factor = 0.68
        spare_vessel_ratio = 1.00
    elif distribution == "heterogeneous":
        load_factor = 0.82
        spare_vessel_ratio = 0.96
    elif distribution == "clustered_outliers":
        load_factor = 0.82
        spare_vessel_ratio = 0.96
    else:
        load_factor = 0.70
        spare_vessel_ratio = 1.00
    records = scale_weights_by_fleet(
        records,
        total_capacity=total_capacity,
        max_point_capacity=max_point_capacity,
        load_factor=load_factor,
        fleet_capacities=[f["capacity_tons"] for f in fleet_cfgs],
        spare_vessel_ratio=spare_vessel_ratio,
    )

    for record in records[1:]:
        lat = float(record["latitude(N)"])
        lon = float(record["longitude(E)"])
        weight = float(record["weight(tons)"])
        base_time = 0.15
        rate = 0.22
        noise = np.random.normal(0, 0.15)

        service = base_time + rate * weight + noise

        service = np.clip(
            service,
            SERVICE_TIME_RANGE[0],
            SERVICE_TIME_RANGE[1]
        )

        dist = haversine_km(depot_lat, depot_lon, lat, lon)
        eta = work_start + dist / speed_kmh

        if distribution == "uniform":
            duration_min = 2.6 + 1.9 * service
            duration_max = 5.0 + 3.4 * service
            slack_before = 1.0
            slack_after = 6.0
            buffer_after_service = 0.75
        elif distribution == "clustered_outliers":
            dist_ratio = dist / max(radius_km, 1.0)
            if dist_ratio > 0.72:
                # [FIX]: Outliers previously had very tight slack (slack_after = 1.6), 
                # which forced multiple dedicated ships to go straight to outliers, causing infeasibility.
                duration_min = 2.5 + 1.5 * service
                duration_max = 5.0 + 2.5 * service
                slack_before = 1.2
                slack_after = 5.5
                buffer_after_service = 0.5
            else:
                duration_min = 2.4 + 1.6 * service
                duration_max = 4.8 + 2.8 * service
                slack_before = 0.5
                slack_after = 3.5
                buffer_after_service = 0.55
        elif distribution == "heterogeneous":
            params = _heterogeneous_window_params(
                dist=dist,
                radius_km=radius_km,
                weight=weight,
                service=service,
                lat=lat,
                lon=lon,
                depot_lat=depot_lat,
                depot_lon=depot_lon,
            )
            eta = eta + params["eta_shift"]
            duration_min = params["duration_min"]
            duration_max = params["duration_max"]
            slack_before = params["slack_before"]
            slack_after = params["slack_after"]
            buffer_after_service = params["buffer_after_service"]
        else:
            duration_min = 2.0 + 1.7 * service
            duration_max = 4.2 + 2.8 * service
            slack_before = 0.75
            slack_after = 4.5
            buffer_after_service = 0.5

        a, b = _build_time_window(
            eta=eta,
            service_h=service,
            work_start=work_start,
            work_end=work_end,
            slack_before=slack_before,
            slack_after=slack_after,
            duration_min=duration_min,
            duration_max=duration_max,
            buffer_after_service=buffer_after_service,
        )

        record["time_windows"] = f"[{a:.1f},{b:.1f}]"
        record["collection_time(h)"] = round(float(service), 2)

    df = pd.DataFrame(records)

    if filename is None:
        filename = f"data/marine_debris_{n_debris_points}_{distribution}.csv"

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    df.to_csv(filename, index=False)
    print(f"Dataset saved: {filename}  ({len(df)} rows)")
    save_distance_matrix(df, filename)

    return df

if __name__ == "__main__":
    generated_files = []

    if GENERATE_ALL_VARIANTS:
        for n_debris in DEBRIS_SIZES:
            for distribution in DISTRIBUTIONS:
                generated_files.extend(
                    generate_dataset_batch(
                        n_debris,
                        distribution,
                        n_maps=MAPS_PER_VARIANT,
                    )
                )
    else:
        generated_files.extend(
            generate_dataset_batch(
                TARGET_DEBRIS_SIZE,
                TARGET_DISTRIBUTION,
                n_maps=MAPS_PER_VARIANT,
            )
        )

    print("=" * 60)
    print(f"Generated {len(generated_files)} datasets:")
    for filename in generated_files:
        print(f"  {filename}")
