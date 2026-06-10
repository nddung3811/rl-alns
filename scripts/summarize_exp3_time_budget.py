from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("results/paper_experiments/exp3_time_budget")
ROOT = DEFAULT_ROOT
UNIFIED_RUNS = ROOT / "all_runs.csv"
LEGACY_ROOT = ROOT / "sequential"
OUT = Path("results/paper_experiments/summary/exp3_time_budget")
POLICIES = {
    "alns": "ALNS",
    "alns_ada": "ALNS-Ada",
    "alns_q": "ALNS-Q",
}
POLICY_SLUGS = {value: key for key, value in POLICIES.items()}
POLICY_COLORS = {"ALNS": "#767676", "ALNS-Ada": "#007f8b", "ALNS-Q": "#c43b2f"}
POLICY_LABELS = {"ALNS": "ALNS", "ALNS-Ada": "ALNS-Ada", "ALNS-Q": "ALNS-Q"}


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
    violation_ok = pd.Series(True, index=frame.index)
    for values in violations:
        violation_ok &= values <= 1e-9
    return feasible & np.isfinite(cost) & violation_ok


def slugify(text: str) -> str:
    return (
        str(text)
        .replace(".csv", "")
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("-", "_")
        .lower()
    )


def configure_paths(root: Path, out: Path | None = None) -> None:
    global ROOT, UNIFIED_RUNS, LEGACY_ROOT, OUT
    ROOT = root
    UNIFIED_RUNS = ROOT / "all_runs.csv"
    LEGACY_ROOT = ROOT / "sequential"
    OUT = out or (ROOT / "summary")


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


def history_index() -> dict[tuple[str, str], list[Path]]:
    """Index sparse cost histories by (dataset_slug, policy)."""
    index: dict[tuple[str, str], list[Path]] = {}
    roots = [ROOT]
    if LEGACY_ROOT.exists():
        roots.append(LEGACY_ROOT)
    for root in roots:
        for slug, policy in POLICIES.items():
            for path in root.glob(f"{slug}/per_run/**/cost_history.csv"):
                dataset_slug = path.parent.parent.name.lower()
                index.setdefault((dataset_slug, policy), []).append(path)
            for path in root.glob(f"{slug}/run_*/{slug}/per_run/**/cost_history.csv"):
                dataset_slug = path.parent.parent.name.lower()
                index.setdefault((dataset_slug, policy), []).append(path)
    return index


def sample_step_history(path: Path, grid: np.ndarray, x_column: str = "time_elapsed") -> np.ndarray:
    frame = pd.read_csv(path)
    if x_column not in frame.columns:
        x_column = "iteration"
    if "best_cost" not in frame.columns:
        return np.full(len(grid), np.nan)
    history = frame[[x_column, "best_cost"]].copy()
    history[x_column] = pd.to_numeric(history[x_column], errors="coerce")
    history["best_cost"] = pd.to_numeric(history["best_cost"], errors="coerce")
    history = history.replace([np.inf, -np.inf], np.nan).dropna().sort_values(x_column)
    history = history.drop_duplicates(x_column, keep="last")
    if history.empty:
        return np.full(len(grid), np.nan)
    values_x = history[x_column].to_numpy(dtype=float)
    values_y = history["best_cost"].to_numpy(dtype=float)
    indices = np.searchsorted(values_x, grid, side="right") - 1
    indices = np.clip(indices, 0, len(values_y) - 1)
    return values_y[indices]


def plot_convergence_by_instance(runs: pd.DataFrame) -> pd.DataFrame:
    index = history_index()
    out_dir = OUT / "convergence_by_instance"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    datasets = sorted(runs["dataset"].dropna().unique(), key=lambda value: (debris_size(value), value))

    for dataset in datasets:
        dataset_slug = slugify(dataset)
        subset = runs[runs["dataset"] == dataset]
        limit = pd.to_numeric(subset.get("time_limit_seconds"), errors="coerce").dropna()
        x_max = float(limit.median()) if not limit.empty and limit.median() > 0 else float(
            pd.to_numeric(subset.get("execution_time"), errors="coerce").max()
        )
        if not np.isfinite(x_max) or x_max <= 0:
            x_max = 1.0
        grid = np.linspace(0.0, x_max, 121)

        fig, ax = plt.subplots(figsize=(8.8, 5.0))
        for policy in POLICIES.values():
            histories = sorted(index.get((dataset_slug, policy), []))
            sampled = []
            for path in histories:
                curve = sample_step_history(path, grid)
                if np.isfinite(curve).any():
                    sampled.append(curve)
            if sampled:
                values = np.vstack(sampled)
                mean_curve = np.nanmean(values, axis=0)
                best_curve = np.nanmin(values, axis=0)
                color = POLICY_COLORS[policy]
                ax.plot(
                    grid,
                    mean_curve,
                    color=color,
                    linewidth=2.2,
                    label=f"{POLICY_LABELS[policy]} mean",
                )
                ax.plot(
                    grid,
                    best_curve,
                    color=color,
                    linewidth=1.8,
                    linestyle="--",
                    label=f"{POLICY_LABELS[policy]} best",
                )
                for x_value, mean_value, best_value in zip(grid, mean_curve, best_curve):
                    rows.append({
                        "dataset": dataset,
                        "policy": policy,
                        "time_elapsed_s": x_value,
                        "mean_best_cost": mean_value,
                        "best_best_cost": best_value,
                        "runs_with_history": len(sampled),
                    })

        if ax.has_data():
            ax.set_title(dataset)
            ax.set_xlabel("Elapsed time (s)")
            ax.set_ylabel("Best feasible cost")
            ax.ticklabel_format(style="plain", axis="y")
            ax.grid(alpha=0.25)
            ax.legend(frameon=False, fontsize=8, ncol=2)
            fig.tight_layout()
            fig.savefig(out_dir / f"{dataset_slug}.png", dpi=180)
            fig.savefig(out_dir / f"{dataset_slug}.pdf")
        plt.close(fig)

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Experiment 3 time-budget results and plot convergence curves.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="directory containing all_runs.csv and per-run histories")
    parser.add_argument("--out", type=Path, help="summary output directory; defaults to <root>/summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_paths(args.root, args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    instance_summary = summarize_instances(runs)
    relative_summary = summarize_relative_gaps(instance_summary)
    convergence_summary = plot_convergence_by_instance(runs)
    runs.to_csv(OUT / "all_runs.csv", index=False)
    instance_summary.to_csv(OUT / "summary_by_instance.csv", index=False)
    relative_summary.to_csv(OUT / "relative_gap_by_size.csv", index=False)
    convergence_summary.to_csv(OUT / "convergence_mean_by_instance_algorithm.csv", index=False)
    print(relative_summary.to_string(index=False))
    print(f"\nWrote Experiment-3 time-budget summary: {OUT}")


if __name__ == "__main__":
    main()
