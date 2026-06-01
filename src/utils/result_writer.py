import csv
import os
from typing import Dict, List, Optional

import config


RESULT_FIELDNAMES = [
    "dataset",
    "algorithm",
    "run_id",
    "run_seed",
    "aggregate_tag",
    "n_debris",
    "fleet_count",
    "feasible",
    "initial_cost",
    "final_cost",
    "execution_time",
    "time_limit_seconds",
    "completed_iterations",
    "stopping_reason",
    "final_routes",
    "used_vessels",
    "avg_capacity_util_pct",
    "max_capacity_util_pct",
    "avg_route_time_h",
    "max_route_time_h",
    "total_tw_violation_h",
    "total_capacity_violation",
    "total_fuel_violation",
]

COMPARISON_SUMMARY_FIELDNAMES = [
    "scope",
    "dataset",
    "algorithm",
    "runs",
    "feasible_runs",
    "best_cost",
    "mean_cost",
    "best_execution_time",
    "mean_execution_time",
    "mean_avg_capacity_util_pct",
    "mean_total_tw_violation_h",
    "mean_total_capacity_violation",
    "mean_total_fuel_violation",
]


def _serialize_routes(final_routes: Optional[List[List[int]]]) -> str:
    """
    Serialize list of vessel routes [[..],[..]] to string.
    Format: each vessel route joined by '-', vessels separated by ';'
    Example: [[1,3],[6]] -> '1-3;6'
    """
    if not final_routes:
        return ""

    parts = []
    for route in final_routes:
        if route:
            parts.append("-".join(str(x) for x in route))

    return ";".join(parts)


def write_result_to_csv(
    dataset_name: str,
    algorithm_name: str,
    initial_solution: List[int],
    final_solution: List[int],
    initial_cost: float,
    final_cost: float,
    execution_time: float,
    final_routes: Optional[List[List[int]]] = None,
    summary: Optional[Dict[str, object]] = None,
    output_file: str = None,
    run_id: Optional[int] = None,
    run_seed: Optional[int] = None,
    aggregate_tag: str = "run",
    time_limit_seconds: Optional[float] = None,
    completed_iterations: Optional[int] = None,
    stopping_reason: str = "",
):
    """Append one compact result row to CSV."""
    if output_file is None:
        output_file = config.OUTPUT_FILE + ".csv"

    os.makedirs(
        os.path.dirname(output_file) if os.path.dirname(output_file) else ".",
        exist_ok=True
    )
    file_exists = os.path.exists(output_file)

    fieldnames = RESULT_FIELDNAMES

    write_header = not file_exists
    if file_exists:
        with open(output_file, "r", newline="", encoding="utf-8") as f:
            first_line = f.readline().strip()
            existing_fieldnames = first_line.split(",") if first_line else []
            if existing_fieldnames != fieldnames:
                backup_path = output_file + ".bak"
                os.replace(output_file, backup_path)
                write_header = True

    with open(output_file, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        writer.writerow({
            "dataset": dataset_name,
            "algorithm": algorithm_name,
            "run_id": "" if run_id is None else run_id,
            "run_seed": "" if run_seed is None else run_seed,
            "aggregate_tag": aggregate_tag,
            "n_debris": "" if summary is None else summary.get("n_debris", ""),
            "fleet_count": "" if summary is None else summary.get("fleet_count", ""),
            "feasible": "" if summary is None else summary.get("feasible", ""),
            "initial_cost": f"{initial_cost:.2f}",
            "final_cost": f"{final_cost:.2f}",
            "execution_time": f"{execution_time:.4f}",
            "time_limit_seconds": "" if time_limit_seconds is None else f"{time_limit_seconds:.4f}",
            "completed_iterations": "" if completed_iterations is None else completed_iterations,
            "stopping_reason": stopping_reason,
            "final_routes": _serialize_routes(final_routes),
            "used_vessels": "" if summary is None else summary.get("used_vessels", ""),
            "avg_capacity_util_pct": "" if summary is None else f"{summary.get('avg_capacity_util_pct', 0.0):.2f}",
            "max_capacity_util_pct": "" if summary is None else f"{summary.get('max_capacity_util_pct', 0.0):.2f}",
            "avg_route_time_h": "" if summary is None else f"{summary.get('avg_route_time_h', 0.0):.2f}",
            "max_route_time_h": "" if summary is None else f"{summary.get('max_route_time_h', 0.0):.2f}",
            "total_tw_violation_h": "" if summary is None else f"{summary.get('total_tw_violation_h', 0.0):.2f}",
            "total_capacity_violation": "" if summary is None else f"{summary.get('total_capacity_violation', 0.0):.6f}",
            "total_fuel_violation": "" if summary is None else f"{summary.get('total_fuel_violation', 0.0):.6f}",
        })


def write_comparison_summary_csv(summary_path: str, summary_rows: List[Dict[str, object]]) -> None:
    os.makedirs(
        os.path.dirname(summary_path) if os.path.dirname(summary_path) else ".",
        exist_ok=True
    )
    with open(summary_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=COMPARISON_SUMMARY_FIELDNAMES)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({key: row.get(key, "") for key in COMPARISON_SUMMARY_FIELDNAMES})
