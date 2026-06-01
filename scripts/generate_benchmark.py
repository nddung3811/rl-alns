from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


SPLIT_BY_ID = {
    1: "test",
    2: "test",
    3: "val",
}


@dataclass(frozen=True)
class FamilySpec:
    demand_ratio: float
    cluster_count: int
    outlier_ratio: float
    tw_width: tuple[float, float]
    cluster_phase_jitter_h: float


@dataclass(frozen=True)
class SizeSpec:
    planning_horizon_h: float
    min_offshore_km: float
    max_offshore_km: float
    sector_angle_deg: float


FAMILY_SPECS = {
    "normal": FamilySpec(
        demand_ratio=0.72,
        cluster_count=0,
        outlier_ratio=0.0,
        tw_width=(14.0, 22.0),
        cluster_phase_jitter_h=2.0,
    ),
    "clustered_outliers": FamilySpec(
        demand_ratio=0.82,
        cluster_count=4,
        outlier_ratio=0.16,
        tw_width=(12.0, 20.0),
        cluster_phase_jitter_h=1.8,
    ),
    "heterogeneous": FamilySpec(
        demand_ratio=0.86,
        cluster_count=3,
        outlier_ratio=0.20,
        tw_width=(10.0, 18.0),
        cluster_phase_jitter_h=2.5,
    ),
}


SIZE_SPECS = {
    10: SizeSpec(planning_horizon_h=36.0, min_offshore_km=6.0, max_offshore_km=38.0, sector_angle_deg=100.0),
    20: SizeSpec(planning_horizon_h=44.0, min_offshore_km=7.0, max_offshore_km=48.0, sector_angle_deg=104.0),
    30: SizeSpec(planning_horizon_h=56.0, min_offshore_km=9.0, max_offshore_km=62.0, sector_angle_deg=110.0),
    50: SizeSpec(planning_horizon_h=72.0, min_offshore_km=12.0, max_offshore_km=85.0, sector_angle_deg=115.0),
    100: SizeSpec(planning_horizon_h=120.0, min_offshore_km=16.0, max_offshore_km=135.0, sector_angle_deg=125.0),
    200: SizeSpec(planning_horizon_h=200.0, min_offshore_km=20.0, max_offshore_km=190.0, sector_angle_deg=130.0),
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return config.EARTH_RADIUS_KM * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def km_to_latlon_offset(lat0: float, dx_km: float, dy_km: float) -> tuple[float, float]:
    dlat = dy_km / 111.32
    dlon = dx_km / (111.32 * math.cos(math.radians(lat0)))
    return dlat, dlon


def safe_radius_km(speed_kmh: float, work_start: float, work_end: float, worst_service_h: float, safety: float) -> float:
    day_h = max(1.0, work_end - work_start)
    budget = max(1.0, day_h - worst_service_h)
    radius = 0.5 * speed_kmh * budget * safety
    return float(np.clip(radius, 15.0, 95.0))


def offshore_to_xy(distance_km: float, relative_angle_rad: float) -> tuple[float, float]:
    """Convert polar offshore coordinates to local xy offsets.

    The positive x-axis is treated as the offshore direction from the coastal
    depot. This keeps the port on the boundary instead of at the field center.
    """
    return distance_km * math.cos(relative_angle_rad), distance_km * math.sin(relative_angle_rad)


def sample_offshore_sector_point(
    rng: np.random.Generator,
    min_km: float,
    max_km: float,
    sector_angle_deg: float,
    nearshore_bias: float = 1.0,
) -> tuple[float, float]:
    half_angle = math.radians(sector_angle_deg / 2.0)
    theta = float(rng.uniform(-half_angle, half_angle))
    # sqrt sampling avoids over-concentrating points near the port while still
    # allowing nearshore debris.
    u = float(rng.beta(nearshore_bias, 1.15))
    distance = min_km + (max_km - min_km) * math.sqrt(u)
    return offshore_to_xy(distance, theta)


def sample_cluster_centers(rng: np.random.Generator, radius_km: float, count: int) -> list[tuple[float, float]]:
    centers: list[tuple[float, float]] = []
    min_sep = 0.22 * radius_km
    attempts = 0
    while len(centers) < count and attempts < 500:
        attempts += 1
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = rng.uniform(0.18 * radius_km, 0.62 * radius_km)
        point = (radius * math.cos(angle), radius * math.sin(angle))
        if all(math.dist(point, c) >= min_sep for c in centers):
            centers.append(point)
    while len(centers) < count:
        angle = 2.0 * math.pi * len(centers) / max(1, count)
        radius = 0.45 * radius_km
        centers.append((radius * math.cos(angle), radius * math.sin(angle)))
    return centers


def sample_offshore_cluster_centers(
    rng: np.random.Generator,
    size_spec: SizeSpec,
    count: int,
) -> list[tuple[float, float]]:
    centers: list[tuple[float, float]] = []
    min_sep = 0.16 * size_spec.max_offshore_km
    attempts = 0
    while len(centers) < count and attempts < 800:
        attempts += 1
        point = sample_offshore_sector_point(
            rng,
            size_spec.min_offshore_km + 0.12 * size_spec.max_offshore_km,
            0.82 * size_spec.max_offshore_km,
            size_spec.sector_angle_deg * 0.86,
            nearshore_bias=1.05,
        )
        if all(math.dist(point, c) >= min_sep for c in centers):
            centers.append(point)
    while len(centers) < count:
        frac = (len(centers) + 1) / (count + 1)
        theta = math.radians(-0.38 * size_spec.sector_angle_deg + frac * 0.76 * size_spec.sector_angle_deg)
        distance = size_spec.min_offshore_km + (0.35 + 0.32 * frac) * (
            size_spec.max_offshore_km - size_spec.min_offshore_km
        )
        centers.append(offshore_to_xy(distance, theta))
    return centers


def generate_normal_points(rng: np.random.Generator, n: int, radius_km: float) -> tuple[list[tuple[float, float]], list[int]]:
    sigma = radius_km / 2.9
    points: list[tuple[float, float]] = []
    labels: list[int] = []
    while len(points) < n:
        dx = float(rng.normal(0.0, sigma))
        dy = float(rng.normal(0.0, sigma))
        if dx * dx + dy * dy <= radius_km * radius_km:
            points.append((dx, dy))
            labels.append(0)
    return points, labels


def generate_offshore_normal_points(
    rng: np.random.Generator,
    n: int,
    size_spec: SizeSpec,
) -> tuple[list[tuple[float, float]], list[int]]:
    points = [
        sample_offshore_sector_point(
            rng,
            size_spec.min_offshore_km,
            size_spec.max_offshore_km,
            size_spec.sector_angle_deg,
            nearshore_bias=0.92,
        )
        for _ in range(n)
    ]
    return points, [0] * n


def generate_clustered_points(
    rng: np.random.Generator,
    n: int,
    radius_km: float,
    spec: FamilySpec,
    heterogeneous: bool = False,
) -> tuple[list[tuple[float, float]], list[int]]:
    centers = sample_cluster_centers(rng, radius_km, spec.cluster_count)
    outlier_count = max(2, int(round(spec.outlier_ratio * n)))
    cluster_points = n - outlier_count
    sigma_base = radius_km / (11.5 if not heterogeneous else 9.5)
    points: list[tuple[float, float]] = []
    labels: list[int] = []

    while len(points) < cluster_points:
        label = len(points) % len(centers)
        cx, cy = centers[label]
        sigma = sigma_base * (1.0 + 0.18 * label if heterogeneous else 1.0)
        dx = float(rng.normal(cx, sigma))
        dy = float(rng.normal(cy, sigma))
        if dx * dx + dy * dy <= radius_km * radius_km:
            points.append((dx, dy))
            labels.append(label)

    while len(points) < n:
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = rng.uniform(0.66 * radius_km, 0.96 * radius_km)
        points.append((radius * math.cos(angle), radius * math.sin(angle)))
        labels.append(len(centers))

    order = rng.permutation(n)
    return [points[i] for i in order], [labels[i] for i in order]


def generate_offshore_clustered_points(
    rng: np.random.Generator,
    n: int,
    size_spec: SizeSpec,
    spec: FamilySpec,
    heterogeneous: bool = False,
) -> tuple[list[tuple[float, float]], list[int]]:
    centers = sample_offshore_cluster_centers(rng, size_spec, spec.cluster_count)
    outlier_count = max(2, int(round(spec.outlier_ratio * n)))
    cluster_points = n - outlier_count
    sigma_base = size_spec.max_offshore_km / (14.0 if not heterogeneous else 11.5)
    points: list[tuple[float, float]] = []
    labels: list[int] = []

    while len(points) < cluster_points:
        label = len(points) % len(centers)
        cx, cy = centers[label]
        sigma = sigma_base * (1.0 + 0.20 * label if heterogeneous else 1.0)
        dx = float(rng.normal(cx, sigma))
        dy = float(rng.normal(cy, sigma))
        distance = math.sqrt(dx * dx + dy * dy)
        angle = abs(math.degrees(math.atan2(dy, dx)))
        if size_spec.min_offshore_km <= distance <= size_spec.max_offshore_km and angle <= size_spec.sector_angle_deg / 2.0:
            points.append((dx, dy))
            labels.append(label)

    while len(points) < n:
        point = sample_offshore_sector_point(
            rng,
            0.68 * size_spec.max_offshore_km,
            size_spec.max_offshore_km,
            size_spec.sector_angle_deg,
            nearshore_bias=1.7,
        )
        points.append(point)
        labels.append(len(centers))

    order = rng.permutation(n)
    return [points[i] for i in order], [labels[i] for i in order]


def scale_weights(weights: np.ndarray, target_total: float, max_weight: float = 8.0) -> np.ndarray:
    scaled = weights * (target_total / max(1e-9, float(weights.sum())))
    scaled = np.clip(scaled, 0.65, max_weight)
    # Rebalance once after clipping so demand ratio stays close to target.
    scaled = scaled * (target_total / max(1e-9, float(scaled.sum())))
    return np.round(np.clip(scaled, 0.65, max_weight), 2)


def sample_weights(rng: np.random.Generator, n: int, family: str, labels: list[int], target_total: float) -> np.ndarray:
    if family == "normal":
        raw = rng.gamma(shape=2.2, scale=1.5, size=n) + 0.8
    elif family == "clustered_outliers":
        raw = rng.gamma(shape=2.0, scale=1.45, size=n) + 0.9
        max_label = max(labels) if labels else 0
        for i, label in enumerate(labels):
            if label == max_label:
                raw[i] *= rng.uniform(1.12, 1.42)
    else:
        raw = rng.gamma(shape=1.8, scale=1.7, size=n) + 0.75
        heavy = rng.choice(n, size=max(1, n // 8), replace=False)
        raw[heavy] *= rng.uniform(1.2, 1.65, size=len(heavy))
    return scale_weights(raw, target_total)


def build_time_window(
    rng: np.random.Generator,
    eta: float,
    width: float,
    service_h: float,
    work_start: float,
    work_end: float,
) -> tuple[float, float]:
    asym = float(np.clip(rng.normal(0.0, 0.13), -0.28, 0.28))
    before = width * (0.52 + asym)
    after = width - before
    start = eta - before
    end = eta + after
    if start < work_start:
        end += work_start - start
        start = work_start
    if end > work_end:
        start -= end - work_end
        end = work_end
    start = max(work_start, start)
    end = min(work_end, end)
    min_width = max(service_h + 0.75, 3.2)
    if end - start < min_width:
        mid = 0.5 * (start + end)
        start = max(work_start, mid - 0.5 * min_width)
        end = min(work_end, start + min_width)
        start = max(work_start, end - min_width)
    return round(start, 1), round(end, 1)


def compute_distance_matrix(coords: list[tuple[float, float]]) -> np.ndarray:
    n = len(coords)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
            mat[i, j] = d
            mat[j, i] = d
    return mat


def dataset_stats(df: pd.DataFrame, dist: np.ndarray, family: str, n: int) -> dict[str, float | int | str]:
    weights = df["weight(tons)"].to_numpy(dtype=float)[1:]
    services = df["collection_time(h)"].to_numpy(dtype=float)[1:]
    depot_dist = dist[0, 1:]
    pair = dist[1:, 1:]
    if len(pair) > 1:
        pair_vals = pair[np.triu_indices_from(pair, k=1)]
    else:
        pair_vals = np.array([0.0])
    tw_widths = []
    for value in df["time_windows"].iloc[1:]:
        left, right = str(value).strip("[]").split(",")
        tw_widths.append(float(right) - float(left))
    fleets = config.select_fleet_by_debris(n)
    total_capacity = sum(f["capacity_tons"] for f in fleets)
    sorted_caps = sorted((float(f["capacity_tons"]) for f in fleets), reverse=True)
    cumulative = 0.0
    capacity_lb = len(sorted_caps)
    for idx, cap in enumerate(sorted_caps, start=1):
        cumulative += cap
        if cumulative + 1e-9 >= float(weights.sum()):
            capacity_lb = idx
            break
    return {
        "family": family,
        "n_debris": n,
        "fleet_count": len(fleets),
        "total_demand": round(float(weights.sum()), 2),
        "total_capacity": round(float(total_capacity), 2),
        "demand_capacity_ratio": round(float(weights.sum()) / max(1e-9, total_capacity), 4),
        "capacity_lower_bound": capacity_lb,
        "depot_dist_mean_km": round(float(np.mean(depot_dist)), 3),
        "depot_dist_max_km": round(float(np.max(depot_dist)), 3),
        "pair_dist_mean_km": round(float(np.mean(pair_vals)), 3),
        "nearest_neighbor_mean_km": round(float(np.mean(np.min(pair + np.eye(len(pair)) * 1e9, axis=1))), 3),
        "tw_width_mean_h": round(float(np.mean(tw_widths)), 3),
        "tw_width_min_h": round(float(np.min(tw_widths)), 3),
        "service_mean_h": round(float(np.mean(services)), 3),
    }


def size_spec_for(n: int) -> SizeSpec:
    if n in SIZE_SPECS:
        return SIZE_SPECS[n]
    nearest = min(SIZE_SPECS, key=lambda k: abs(k - n))
    return SIZE_SPECS[nearest]


def create_dataset(
    root: Path,
    n: int,
    family: str,
    map_id: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    spec = FAMILY_SPECS[family]
    size_spec = size_spec_for(n)
    speed_kmh = float(getattr(config, "VESSEL_SPEED_FOR_DATASET", 24.0))
    work_start = float(config.WORK_START_TIME)
    work_end = work_start + size_spec.planning_horizon_h
    depot_lat = float(config.DEPOT_LAT)
    depot_lon = float(config.DEPOT_LON)
    radius_km = size_spec.max_offshore_km

    if family == "normal":
        offsets, labels = generate_offshore_normal_points(rng, n, size_spec)
    else:
        offsets, labels = generate_offshore_clustered_points(
            rng,
            n,
            size_spec,
            spec,
            heterogeneous=(family == "heterogeneous"),
        )

    fleets = config.select_fleet_by_debris(n)
    total_capacity = sum(f["capacity_tons"] for f in fleets)
    target_total = total_capacity * spec.demand_ratio * float(rng.uniform(0.985, 1.015))
    weights = sample_weights(rng, n, family, labels, target_total)

    records = [{
        "no.": 1,
        "latitude(N)": round(depot_lat, 6),
        "longitude(E)": round(depot_lon, 6),
        "time_windows": "",
        "weight(tons)": 0.0,
        "collection_time(h)": 0.0,
    }]

    cluster_phase = {
        label: rng.uniform(-spec.cluster_phase_jitter_h, spec.cluster_phase_jitter_h)
        for label in set(labels)
    }
    coords = [(depot_lat, depot_lon)]
    for idx, ((dx, dy), label, weight) in enumerate(zip(offsets, labels, weights), start=2):
        dlat, dlon = km_to_latlon_offset(depot_lat, dx, dy)
        lat = depot_lat + dlat
        lon = depot_lon + dlon
        dist = math.sqrt(dx * dx + dy * dy)
        dist_ratio = dist / max(radius_km, 1e-9)
        service = float(np.clip(0.34 + 0.135 * weight + rng.normal(0.0, 0.08), 0.45, 1.55))
        eta = work_start + dist / max(speed_kmh, 1e-9)
        eta += cluster_phase.get(label, 0.0)
        eta += rng.normal(0.0, 1.25 + 3.5 * dist_ratio)
        eta = float(np.clip(eta, work_start + 1.0, work_end - 2.0))
        width_min, width_max = spec.tw_width
        width = float(rng.uniform(width_min, width_max))
        if family == "heterogeneous" and dist_ratio > 0.72:
            width -= rng.uniform(0.5, 1.6)
        width = float(np.clip(width, 8.0, 24.0))
        tw_start, tw_end = build_time_window(rng, eta, width, service, work_start, work_end)

        coords.append((lat, lon))
        records.append({
            "no.": idx,
            "latitude(N)": round(lat, 6),
            "longitude(E)": round(lon, 6),
            "time_windows": f"[{tw_start:.1f},{tw_end:.1f}]",
            "weight(tons)": round(float(weight), 2),
            "collection_time(h)": round(service, 2),
        })

    df = pd.DataFrame(records)
    dist = compute_distance_matrix(coords)
    split = SPLIT_BY_ID.get(map_id, "train")
    subdir = root / "datasets" / split / f"{n}_{family}"
    subdir.mkdir(parents=True, exist_ok=True)
    filename = f"marine_debris_{n}_{family}_{map_id:02d}.csv"
    csv_path = subdir / filename
    df.to_csv(csv_path, index=False)

    dist_dir = root / "distance"
    dist_dir.mkdir(parents=True, exist_ok=True)
    matrix_name = f"distance_matrix_{n}_{family}_{map_id:02d}.npy"
    np.save(dist_dir / matrix_name, dist)

    stats = dataset_stats(df, dist, family, n)
    stats.update({
        "map_id": map_id,
        "seed": seed,
        "split": split,
        "csv_path": str(csv_path.relative_to(root / "datasets")).replace(os.sep, "/"),
        "distance_matrix": matrix_name,
        "radius_km": round(radius_km, 3),
        "planning_horizon_h": round(size_spec.planning_horizon_h, 3),
        "min_offshore_km": round(size_spec.min_offshore_km, 3),
        "max_offshore_km": round(size_spec.max_offshore_km, 3),
        "sector_angle_deg": round(size_spec.sector_angle_deg, 3),
        "outlier_ratio": spec.outlier_ratio,
        "cluster_count": spec.cluster_count,
    })
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible offshore marine debris benchmark datasets.")
    parser.add_argument("--root", default="benchmark_marine_debris", help="Output root directory.")
    parser.add_argument("--sizes", default="10,20,30,50,100,200", help="Comma-separated debris sizes.")
    parser.add_argument("--families", default="normal,clustered_outliers,heterogeneous", help="Comma-separated families.")
    parser.add_argument("--maps", type=int, default=10, help="Instances per size/family.")
    parser.add_argument("--seed", type=int, default=20260522, help="Base seed.")
    args = parser.parse_args()

    root = Path(args.root)
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    families = [x.strip() for x in args.families.split(",") if x.strip()]
    for family in families:
        if family not in FAMILY_SPECS:
            raise ValueError(f"Unknown family: {family}")

    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in sizes:
        for family in families:
            for map_id in range(1, args.maps + 1):
                seed = args.seed + n * 1000 + map_id * 17 + sum(ord(c) for c in family)
                rows.append(create_dataset(root, n, family, map_id, seed))

    manifest_path = root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = pd.DataFrame(rows).groupby(["family", "n_debris"], as_index=False).agg({
        "fleet_count": "mean",
        "total_demand": "mean",
        "total_capacity": "mean",
        "demand_capacity_ratio": "mean",
        "capacity_lower_bound": "mean",
        "depot_dist_mean_km": "mean",
        "depot_dist_max_km": "mean",
        "tw_width_mean_h": "mean",
        "tw_width_min_h": "mean",
        "service_mean_h": "mean",
        "planning_horizon_h": "mean",
        "min_offshore_km": "mean",
        "max_offshore_km": "mean",
        "sector_angle_deg": "mean",
    })
    summary.to_csv(root / "manifest_summary.csv", index=False)

    readme = root / "README.md"
    readme.write_text(
        "# Marine debris routing benchmark\n\n"
        "Generated by `scripts/generate_benchmark.py`.\n\n"
        "Each instance is a routing-ready offshore debris-location state at planning time. "
        "The depot is treated as a coastal operating base, while debris points "
        "are generated in an offshore sector rather than symmetrically around "
        "the depot. Larger instances use wider operating-hour planning horizons "
        "and larger offshore fields.\n\n"
        "Splits are deterministic: instances 01-02 are test, 03 is validation, 04-10 are calibration instances stored below `train/`.\n"
        "Use with the existing runner by setting:\n\n"
        "```powershell\n"
        "$env:MAIN_DATA_FILE='benchmark_marine_debris/datasets'\n"
        "$env:MAIN_DISTANCE_MATRIX_FILE='benchmark_marine_debris/distance'\n"
        "```\n\n"
        "The benchmark keeps the original CSV schema but adds `manifest.csv` and "
        "`manifest_summary.csv` for paper reporting.\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} datasets to {root}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
