"""Utility functions for experiments, reporting, and run artifacts."""

import csv
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from src.utils.fitness import route_constraint_report
from src.utils.result_writer import RESULT_FIELDNAMES


def stabilize_seed(*parts, base_seed: int | None = None) -> int:
    """Generate stable seed from multiple parts."""
    if base_seed is None:
        base_seed = int(os.environ.get("MAIN_BASE_SEED", "20260404"))
    text = "|".join(str(part) for part in parts)
    return base_seed + sum((idx + 1) * ord(ch) for idx, ch in enumerate(text))


def dataset_sort_key(filename: str):
    """Sort dataset files by debris count, distribution, then filename."""
    stem = Path(filename).stem
    parts = stem.split("_")

    try:
        n_debris = int(parts[2])
    except (IndexError, ValueError):
        n_debris = math.inf

    distribution = parts[3] if len(parts) > 3 else ""
    distribution_order = {
        "uniform": 0,
        "normal": 1,
        "exponential": 2,
    }

    return (
        n_debris,
        distribution_order.get(distribution, 99),
        filename,
    )


def slugify(text: str) -> str:
    """Convert text to slug format."""
    return (
        str(text)
        .replace(".csv", "")
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("-", "_")
        .lower()
    )


def create_run_output_dir(root_dir: Path | str | None = None) -> Path:
    """Create timestamped output directory for run results."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(root_dir) if root_dir is not None else Path("results") / "comparative_runs"
    run_dir = base_dir / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def initialize_csv_file(path: Path | str) -> Path:
    """Create a CSV file with the shared result header."""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=RESULT_FIELDNAMES)
        writer.writeheader()
    return csv_path


def build_run_summary(dataset_name: str, dataset: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build comprehensive summary of algorithm run.
    
    Args:
        dataset_name: Name of dataset
        dataset: MarineDataset instance
        result: Result dictionary from algorithm
        
    Returns:
        Dictionary with detailed performance metrics
    """
    routes = result.get("final_routes") or []
    report = route_constraint_report(routes, dataset)
    vessels = report["vessels"]

    used_vessels = sum(1 for route in routes if route)
    total_capacity = sum(f["capacity_tons"] for f in dataset.fleets)
    avg_capacity_util_pct = (
        sum(v["capacity_utilization_pct"] for v in vessels) / len(vessels)
        if vessels else 0.0
    )
    max_capacity_util_pct = max(
        (v["capacity_utilization_pct"] for v in vessels),
        default=0.0
    )
    avg_route_time_h = (
        sum(v["route_time"] for v in vessels) / len(vessels)
        if vessels else 0.0
    )
    max_route_time_h = max(
        (v["route_time"] for v in vessels),
        default=0.0
    )
    total_tw_violation_h = sum(v["time_window_violation"] for v in vessels)
    total_capacity_violation = sum(v["capacity_violation"] for v in vessels)
    total_fuel_violation = sum(v["fuel_violation"] for v in vessels)
    avg_tw_slack_h = (
        sum(v["avg_tw_slack"] for v in vessels) / len(vessels)
        if vessels else 0.0
    )
    total_service_points = sum(v["service_points"] for v in vessels)
    feasible = (
        len(report["duplicate_nodes"]) == 0
        and len(report["missing_nodes"]) == 0
        and len(report["extra_nodes"]) == 0
        and total_tw_violation_h <= 1e-9
        and total_capacity_violation <= 1e-9
        and total_fuel_violation <= 1e-9
        and math.isfinite(result["final_cost"])
    )

    return {
        "dataset": dataset_name,
        "algorithm": result.get("algorithm_name", ""),
        "n_debris": len(dataset.debris_indices),
        "fleet_count": len(dataset.fleets),
        "feasible": feasible,
        "used_vessels": used_vessels,
        "total_debris": report["total_debris"],
        "total_capacity": total_capacity,
        "avg_capacity_util_pct": avg_capacity_util_pct,
        "max_capacity_util_pct": max_capacity_util_pct,
        "avg_route_time_h": avg_route_time_h,
        "max_route_time_h": max_route_time_h,
        "total_tw_violation_h": total_tw_violation_h,
        "total_capacity_violation": total_capacity_violation,
        "total_fuel_violation": total_fuel_violation,
        "avg_tw_slack_h": avg_tw_slack_h,
        "total_service_points": total_service_points,
        "duplicate_nodes": report["duplicate_nodes"],
        "missing_nodes": report["missing_nodes"],
        "extra_nodes": report["extra_nodes"],
        "vessels": vessels,
    }


