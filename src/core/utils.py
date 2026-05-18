"""Utility functions for experiments, reporting, and run artifacts."""

import csv
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from src.utils.fitness import route_constraint_report
from src.utils.result_writer import RESULT_FIELDNAMES


def stabilize_seed(*parts) -> int:
    """Generate stable seed from multiple parts."""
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
        "avg_tw_slack_h": avg_tw_slack_h,
        "total_service_points": total_service_points,
        "duplicate_nodes": report["duplicate_nodes"],
        "missing_nodes": report["missing_nodes"],
        "extra_nodes": report["extra_nodes"],
        "vessels": vessels,
    }


def format_algorithm_report(algorithm_name: str, result: Dict[str, Any], summary: Dict[str, Any]) -> str:
    """Generate formatted report string for algorithm results."""
    lines = [
        f"{algorithm_name} completed in {result['execution_time']:.4f} seconds",
        f"Initial cost: {result['initial_cost']:.2f}",
        f"Final   cost: {result['final_cost']:.2f}",
        "Outcome: "
        f"{'feasible' if summary['feasible'] else 'infeasible'} | "
        f"used_vessels={summary['used_vessels']}/{summary['fleet_count']} | "
        f"total_debris={summary['total_debris']:.2f}/{summary['total_capacity']:.2f} tons",
        "Aggregate: "
        f"avg_util={summary['avg_capacity_util_pct']:.1f}% | "
        f"max_util={summary['max_capacity_util_pct']:.1f}% | "
        f"avg_route_time={summary['avg_route_time_h']:.2f} h | "
        f"max_route_time={summary['max_route_time_h']:.2f} h | "
        f"tw_violation={summary['total_tw_violation_h']:.2f} h | "
        f"avg_tw_slack={summary['avg_tw_slack_h']:.2f} h",
    ]
    
    routes = result.get("final_routes", [])
    if routes:
        lines.append("Final routes by vessel:")
        for k, route in enumerate(routes, start=1):
            lines.append(f"  Vessel {k}: {route}")
    
    return "\n".join(lines) + "\n"


def format_comparison_table(dataset_name: str, summaries: List[Dict[str, Any]]) -> str:
    """Generate formatted comparison table for multiple algorithms."""
    feasible_costs = [
        item["best_cost"]
        for item in summaries
        if item["feasible_runs"] > 0 and math.isfinite(item["best_cost"])
    ]
    best_cost = min(feasible_costs) if feasible_costs else math.inf

    lines = [f"Comparison summary for {dataset_name}:"]
    header = (
        f"{'Algorithm':<12}"
        f"{'BestCost':>12}"
        f"{'MeanCost':>12}"
        f"{'Gap%':>10}"
        f"{'BestT':>10}"
        f"{'MeanT':>10}"
        f"{'Feas':>8}"
        f"{'Used':>8}"
        f"{'AvgUtil':>10}"
        f"{'TWViol':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for item in summaries:
        gap_pct = (
            100.0 * (item["best_cost"] - best_cost) / best_cost
            if math.isfinite(best_cost) and best_cost > 0 and math.isfinite(item["best_cost"])
            else math.inf
        )
        gap_txt = f"{gap_pct:.2f}" if math.isfinite(gap_pct) else "NA"
        best_txt = f"{item['best_cost']:.2f}" if math.isfinite(item["best_cost"]) else "inf"
        mean_txt = f"{item['mean_cost']:.2f}" if math.isfinite(item["mean_cost"]) else "inf"

        lines.append(
            f"{item['algorithm']:<12}"
            f"{best_txt:>12}"
            f"{mean_txt:>12}"
            f"{gap_txt:>10}"
            f"{item['best_execution_time']:>10.2f}"
            f"{item['mean_execution_time']:>10.2f}"
            f"{item['feasible_runs']:>8}"
            f"{item['best_summary']['used_vessels']:>8}"
            f"{item['mean_avg_capacity_util_pct']:>10.1f}"
            f"{item['mean_total_tw_violation_h']:>10.2f}"
        )
    
    return "\n".join(lines) + "\n"


def ensure_algorithm_dirs(run_output_dir: Path, algorithm_slug: str) -> Dict[str, Path]:
    """Create algorithm-specific output directories."""
    base_dir = run_output_dir / algorithm_slug
    figures_dir = base_dir / "figures"
    per_run_dir = base_dir / "per_run"
    
    figures_dir.mkdir(parents=True, exist_ok=True)
    per_run_dir.mkdir(parents=True, exist_ok=True)
    
    return {
        "base_dir": base_dir,
        "figures_dir": figures_dir,
        "per_run_dir": per_run_dir,
    }
