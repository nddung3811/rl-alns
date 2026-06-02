from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results/paper_experiments/exp3_time_budget")
UNIFIED_RUNS = ROOT / "all_runs.csv"
LEGACY_ROOT = ROOT / "sequential"
OUT = Path("results/paper_experiments/summary/exp3_time_budget")
POLICIES = {
    "alns": "ALNS",
    "alns_ada": "ALNS-Ada",
    "alns_q": "ALNS-Q",
}


def latest_all_runs(slug: str) -> Path:
    candidates = sorted((LEGACY_ROOT / slug).glob("run_*/all_runs.csv"))
    if not candidates:
        raise FileNotFoundError(f"No completed run found for {slug} below {LEGACY_ROOT}")
    return candidates[-1]


def debris_size(dataset: str) -> int:
    match = re.search(r"marine_debris_(\d+)_", dataset)
    if not match:
        raise ValueError(f"Cannot parse debris size from dataset: {dataset}")
    return int(match.group(1))


def strict_feasible(frame: pd.DataFrame) -> pd.Series:
    feasible = frame["feasible"].astype(str).str.lower().isin(("true", "1", "yes"))
    cost = pd.to_numeric(frame["final_cost"], errors="coerce")
    violations = []
    for name in (
        "total_tw_violation_h",
        "total_capacity_violation",
        "total_fuel_violation",
    ):
        values = frame[name] if name in frame else pd.Series(0.0, index=frame.index)
        violations.append(pd.to_numeric(values, errors="coerce").fillna(0.0))
    return feasible & np.isfinite(cost) & all(values <= 1e-9 for values in violations)


def load_runs() -> pd.DataFrame:
    if UNIFIED_RUNS.exists():
        runs = pd.read_csv(UNIFIED_RUNS, low_memory=False)
        runs["policy"] = runs["algorithm"]
        runs["source_file"] = UNIFIED_RUNS.as_posix()
    else:
        frames = []
        for slug, policy in POLICIES.items():
            source = latest_all_runs(slug)
            frame = pd.read_csv(source, low_memory=False)
            frame["policy"] = policy
            frame["source_file"] = source.as_posix()
            frames.append(frame)
        runs = pd.concat(frames, ignore_index=True)
    runs["dataset"] = runs["dataset"].astype(str).str.replace("\\", "/", regex=False)
    runs["n_debris"] = runs["dataset"].map(debris_size)
    for name in (
        "run_id",
        "final_cost",
        "execution_time",
        "time_limit_seconds",
        "completed_iterations",
    ):
        runs[name] = pd.to_numeric(runs.get(name), errors="coerce")
    runs["strict_feasible"] = strict_feasible(runs)
    return runs


def summarize_instances(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, n_debris, policy), group in runs.groupby(
        ["dataset", "n_debris", "policy"]
    ):
        usable = group[group["strict_feasible"]]
        rows.append(
            {
                "dataset": dataset,
                "n_debris": n_debris,
                "policy": policy,
                "runs": len(group),
                "strict_feasible_runs": int(group["strict_feasible"].sum()),
                "strict_feasible_rate": group["strict_feasible"].mean(),
                "best_cost": usable["final_cost"].min(),
                "mean_cost": usable["final_cost"].mean(),
                "std_cost": usable["final_cost"].std(ddof=0),
                "mean_execution_time_s": group["execution_time"].mean(),
                "mean_completed_iterations": group["completed_iterations"].mean(),
                "configured_time_limit_s": group["time_limit_seconds"].median(),
            }
        )
    return pd.DataFrame(rows).sort_values(["n_debris", "dataset", "policy"])


def summarize_relative_gaps(instance_summary: pd.DataFrame) -> pd.DataFrame:
    costs = instance_summary.pivot(index="dataset", columns="policy", values="mean_cost")
    best = costs.min(axis=1)
    relative_gap = costs.subtract(best, axis=0).divide(best.abs(), axis=0) * 100.0
    sizes = instance_summary.drop_duplicates("dataset").set_index("dataset")["n_debris"]
    rows = []
    for policy in costs.columns:
        for n_debris, datasets in sizes.groupby(sizes).groups.items():
            values = relative_gap.loc[list(datasets), policy].dropna()
            rows.append(
                {
                    "n_debris": n_debris,
                    "policy": policy,
                    "datasets": len(values),
                    "mean_relative_gap_pct": values.mean(),
                    "median_relative_gap_pct": values.median(),
                    "instance_wins": int((values <= 1e-12).sum()),
                }
            )
    return pd.DataFrame(rows).sort_values(["n_debris", "policy"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    instance_summary = summarize_instances(runs)
    relative_summary = summarize_relative_gaps(instance_summary)
    runs.to_csv(OUT / "all_runs.csv", index=False)
    instance_summary.to_csv(OUT / "summary_by_instance.csv", index=False)
    relative_summary.to_csv(OUT / "relative_gap_by_size.csv", index=False)
    print(relative_summary.to_string(index=False))
    print(f"\nWrote Experiment-3 time-budget summary: {OUT}")


if __name__ == "__main__":
    main()
