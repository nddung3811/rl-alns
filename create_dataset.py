import pandas as pd
import numpy as np
from math import sin, cos, sqrt, atan2, radians
import config
import os

np.random.seed(42)

N_DEBRIS = 100
DISTRIBUTION = "exponential"  # kept for single-run compatibility
DEBRIS_SIZES = [30]
DISTRIBUTIONS = [ "heterogeneous"]#"uniform",, , "exponential"
SERVICE_TIME_RANGE = (0.5, 1.5)
GENERATE_ALL_VARIANTS = True
TARGET_DEBRIS_SIZE = 30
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


def _independent_total_load_target(n_debris_points, distribution):
    load_cfg = getattr(config, "DATASET_LOAD_CONFIG", {})
    avg_map = load_cfg.get("target_avg_weight_by_distribution", {})
    target_avg = float(avg_map.get(distribution, avg_map.get("normal", 3.3)))
    jitter_pct = float(load_cfg.get("target_total_weight_jitter_pct", 0.0))
    jitter_scale = 1.0
    if jitter_pct > 0:
        jitter_scale = float(np.random.uniform(1.0 - jitter_pct, 1.0 + jitter_pct))
    return max(1.0, n_debris_points * target_avg * jitter_scale)


def scale_weights_to_target(
    records,
    target_total,
    max_point_capacity,
):
    weights = np.array([
        r["weight(tons)"]
        for r in records[1:]
    ], dtype=float)

    total_current = float(weights.sum())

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
        r = np.random.uniform(0.58 * radius_km, 0.82 * radius_km)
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
    duration_min=5.0,
    duration_max=9.0,
    buffer_after_service=0.75,
):
    tw_width = np.random.uniform(duration_min, duration_max)

    asym = np.clip(
        np.random.normal(0.0, 0.08),
        -0.20,
        0.20
    )

    before = tw_width * (0.5 + asym)
    after = tw_width - before

    a = eta - before
    b = eta + after

    # Clip to working horizon
    a = max(work_start, a)
    b = min(work_end, b)

    # Ensure feasible servicing margin
    min_needed = service_h + buffer_after_service

    if b - a < min_needed:
        deficit = min_needed - (b - a)

        if a - deficit >= work_start:
            a -= deficit
        else:
            b = min(work_end, b + deficit)

    return round(a, 1), round(b, 1)


def _eta_from_distance(dist_km, speed_kmh, work_start):
    """Travel-driven ETA baseline (no deterministic directional phase locking)."""
    return work_start + dist_km / max(speed_kmh, 1e-9)


def _drift_uncertainty_sigma(dist_km, radius_km, distribution):
    """
    Continuous drift uncertainty model.

    Sigma increases smoothly with offshore distance:
    - coastal debris -> lower uncertainty
    - offshore debris -> higher uncertainty
    """
    drift_cfg = getattr(config, "DATASET_DRIFT_CONFIG", {})
    base_sigma = float(drift_cfg.get("base_sigma_h", 0.30))
    offshore_sigma = float(drift_cfg.get("offshore_sigma_h", 1.10))
    distance_power = float(drift_cfg.get("distance_power", 1.25))
    sigma_min = float(drift_cfg.get("sigma_min_h", 0.18))
    sigma_max = float(drift_cfg.get("sigma_max_h", 2.20))

    dist_ratio = float(np.clip(dist_km / max(radius_km, 1.0), 0.0, 1.0))
    sigma = base_sigma + offshore_sigma * (dist_ratio ** distance_power)
    sigma *= 0.65
    sigma = min(sigma, 0.9)

    # Mild distribution-specific scaling, kept weak to avoid artificial phase structure.
    if distribution == "clustered_outliers":
        sigma *= 1.08
    elif distribution == "uniform":
        sigma *= 0.95

    return float(np.clip(sigma, sigma_min, sigma_max)), dist_ratio


def _sample_eta_with_drift(eta_base, sigma_h, work_start, work_end):
    """ETA = travel-based baseline + stochastic drift noise."""
    eta = eta_base + np.random.normal(0.0, sigma_h)
    return float(np.clip(eta, work_start + 0.30, work_end - 0.80))


def _validity_window_params(
    sigma_h,
    dist_ratio,
    service_h,
    weight_tons,
    distribution,
):
    """
    Build TW parameters around ETA as a validity interval.

    Design goals:
    - lower uncertainty -> wider TW
    - higher uncertainty/offshore -> narrower TW
    - moderate overlap, constrained but still mobile search space
    """
    sigma_min = 0.18
    sigma_max = 2.20
    uncertainty_norm = float(np.clip((sigma_h - sigma_min) / (sigma_max - sigma_min), 0.0, 1.0))

    tw_width = 7.2 - 2.0 * uncertainty_norm
    tw_width += 0.45 * (service_h - 0.8)
    tw_width -= 0.20 * max(0.0, weight_tons - 4.0)
    tw_width += np.random.uniform(-0.35, 0.35)

    if distribution in {"heterogeneous", "clustered_outliers"}:
        tw_width -= 0.08 * dist_ratio

    tw_width = float(np.clip(tw_width, 3.2, 7.2))

    asym = float(np.clip(np.random.normal(0.0, 0.12), -0.25, 0.25))
    half = 0.5 * tw_width
    slack_before = max(0.20, half * (1.0 + asym))
    slack_after = max(0.20, tw_width - slack_before)

    duration_base = 0.65 * tw_width + 1.10 * service_h + 0.05 * max(0.0, weight_tons - 3.0)
    duration_min = max(service_h + 0.25, duration_base * 0.72)
    duration_max = max(duration_min + 0.40, min(duration_base * 1.25, tw_width + service_h + 1.40))

    buffer_after_service = float(np.clip(0.35 + 0.25 * (1.0 - uncertainty_norm), 0.30, 0.60))

    return {
        "duration_min": float(np.clip(duration_min, 1.5, 7.0)),
        "duration_max": float(np.clip(duration_max, 2.0, 9.5)),
        "slack_before": float(slack_before),
        "slack_after": float(slack_after),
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
        radius_safety = 0.30
    elif distribution in {"clustered_outliers", "heterogeneous"}:
        radius_safety = 0.36
    else:
        radius_safety = 0.33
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
    max_point_capacity = max(f["capacity_tons"] for f in fleet_cfgs)
    load_cfg = getattr(config, "DATASET_LOAD_CONFIG", {})
    load_mode = str(load_cfg.get("mode", "independent")).strip().lower()
    if load_mode == "independent":
        target_total = _independent_total_load_target(n_debris_points, distribution)
        records = scale_weights_to_target(
            records,
            target_total=target_total,
            max_point_capacity=max_point_capacity,
        )

    for record in records[1:]:
        lat = float(record["latitude(N)"])
        lon = float(record["longitude(E)"])
        weight = float(record["weight(tons)"])
        base_time = 0.15
        rate = 0.16
        noise = np.random.normal(0, 0.15)

        service = base_time + rate * weight + noise

        service = np.clip(
            service,
            SERVICE_TIME_RANGE[0],
            SERVICE_TIME_RANGE[1]
        )

        dist = haversine_km(depot_lat, depot_lon, lat, lon)
        eta_base = _eta_from_distance(dist, speed_kmh, work_start)
        sigma_h, dist_ratio = _drift_uncertainty_sigma(dist, radius_km, distribution)
        eta = _sample_eta_with_drift(eta_base, sigma_h, work_start, work_end)

        # Time window models predicted debris-position validity around ETA.
        params = _validity_window_params(
            sigma_h=sigma_h,
            dist_ratio=dist_ratio,
            service_h=service,
            weight_tons=weight,
            distribution=distribution,
        )
        duration_min = params["duration_min"]
        duration_max = params["duration_max"]
        slack_before = params["slack_before"]
        slack_after = params["slack_after"]
        buffer_after_service = params["buffer_after_service"]

        a, b = _build_time_window(
            eta=eta,
            service_h=service,
            work_start=work_start,
            work_end=work_end,
            duration_min=duration_min,
            duration_max=duration_max,
            buffer_after_service=buffer_after_service,
        )
        min_width = 4.0

        if b - a < min_width:
            mid = (a + b) / 2
            a = max(work_start, mid - min_width / 2)
            b = min(work_end, mid + min_width / 2)
            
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
