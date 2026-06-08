from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path("results/paper_experiments/exp4_ablation")
OUT = ROOT / "summary"
VARIANTS = (
    "full",
    "no_q",
    "no_bridge",
    "no_neighbor",
    "no_compact_state",
    "no_pressure_state",
)
LABELS = {
    "full": "\u0110\u1ea7y \u0111\u1ee7",
    "no_q": "Kh\u00f4ng d\u00f9ng Q-value",
    "no_bridge": "Kh\u00f4ng d\u00f9ng c\u1ea7u n\u1ed1i",
    "no_neighbor": "Kh\u00f4ng d\u00f9ng l\u00e1ng gi\u1ec1ng",
    "no_compact_state": "Kh\u00f4ng d\u00f9ng tr\u1ea1ng th\u00e1i g\u1ecdn tuy\u1ebfn",
    "no_pressure_state": "Kh\u00f4ng d\u00f9ng tr\u1ea1ng th\u00e1i \u00e1p l\u1ef1c",
}


def _latest_all_runs(variant: str) -> Path | None:
    paths = sorted((ROOT / variant).glob("run_*/all_runs.csv"))
    return paths[-1] if paths else None


def _numeric(frame: pd.DataFrame, name: str, fill: float | None = None) -> pd.Series:
    if name not in frame:
        series = pd.Series(np.nan, index=frame.index, dtype=float)
    else:
        series = pd.to_numeric(frame[name], errors="coerce")
    return series.fillna(fill) if fill is not None else series


def _prepare(frame: pd.DataFrame, variant: str, source: Path) -> pd.DataFrame:
    frame = frame.copy()
    frame["variant"] = variant
    frame["source_file"] = source.as_posix()
    frame["dataset"] = frame["dataset"].astype(str).str.replace("\\", "/", regex=False)
    for name in (
        "run_id",
        "final_cost",
        "execution_time",
        "used_vessels",
        "total_capacity_violation",
        "total_fuel_violation",
        "total_tw_violation_h",
    ):
        frame[name] = _numeric(frame, name)
    feasible = frame["feasible"].astype(str).str.lower().isin(("true", "1", "yes"))
    frame["strict_feasible"] = (
        feasible
        & np.isfinite(frame["final_cost"])
        & (_numeric(frame, "total_capacity_violation", 0.0) <= 1e-9)
        & (_numeric(frame, "total_fuel_violation", 0.0) <= 1e-9)
        & (_numeric(frame, "total_tw_violation_h", 0.0) <= 1e-9)
    )
    return frame


def _summarize(runs: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows = []
    for key, group in runs.groupby(group_columns):
        if not isinstance(key, tuple):
            key = (key,)
        feasible = group[group["strict_feasible"]]
        row = dict(zip(group_columns, key))
        row.update(
            {
                "runs": len(group),
                "strict_feasible_runs": int(group["strict_feasible"].sum()),
                "feasible_rate": float(group["strict_feasible"].mean()),
                "best_cost": feasible["final_cost"].min(),
                "mean_cost": feasible["final_cost"].mean(),
                "std_cost": feasible["final_cost"].std(ddof=0),
                "mean_used_vessels": feasible["used_vessels"].mean(),
                "mean_time_s": group["execution_time"].mean(),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_columns)


def _paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    usable = runs[runs["strict_feasible"]]
    wide = usable.pivot(index=["dataset", "run_id"], columns="variant", values="final_cost")
    rows = []
    if "full" not in wide:
        return pd.DataFrame(rows)
    for variant in VARIANTS[1:]:
        if variant not in wide:
            continue
        pairs = wide[["full", variant]].dropna()
        delta_pct = (pairs[variant] - pairs["full"]) / pairs["full"].abs() * 100.0
        if delta_pct.empty:
            continue
        if np.allclose(delta_pct.to_numpy(), 0.0):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = wilcoxon(delta_pct, alternative="two-sided")
        rows.append(
            {
                "variant": variant,
                "paired_runs": len(delta_pct),
                "mean_relative_delta_pct": delta_pct.mean(),
                "median_relative_delta_pct": delta_pct.median(),
                "variant_better_runs": int((delta_pct < 0).sum()),
                "ties": int((delta_pct == 0).sum()),
                "variant_worse_runs": int((delta_pct > 0).sum()),
                "wilcoxon_statistic": statistic,
                "wilcoxon_two_sided_p_value": p_value,
            }
        )
    return pd.DataFrame(rows)


def _normalized_summary(dataset_summary: pd.DataFrame) -> pd.DataFrame:
    means = dataset_summary.pivot(index="dataset", columns="variant", values="mean_cost")
    if "full" not in means:
        return pd.DataFrame()
    relative = means.subtract(means["full"], axis=0).divide(means["full"].abs(), axis=0) * 100.0
    rows = []
    for variant in relative.columns:
        values = relative[variant].dropna()
        rows.append(
            {
                "variant": variant,
                "datasets": len(values),
                "mean_relative_gap_pct": values.mean(),
                "median_relative_gap_pct": values.median(),
            }
        )
    return pd.DataFrame(rows).sort_values("variant")


def _plot(normalized: pd.DataFrame) -> None:
    selected = normalized.set_index("variant").reindex(VARIANTS).dropna(subset=["mean_relative_gap_pct"])
    if selected.empty or "full" not in selected.index:
        return
    gaps = selected["mean_relative_gap_pct"]
    colors = ["#2A8C6A" if name == "full" else "#4361A6" for name in selected.index]
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    positions = np.arange(len(selected))
    bars = axis.bar(positions, gaps, color=colors)
    for bar, value in zip(bars, gaps):
        axis.annotate(
            f"{value:.2f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4 if value >= 0 else -12),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axis.axhline(0, color="#333333", linewidth=0.9)
    axis.set_xticks(positions, [LABELS[name] for name in selected.index], rotation=18, ha="right")
    axis.set_ylabel("Chênh lệch chi phí TB so với cấu hình đầy đủ (%)")
    axis.set_title("Kết quả phân tích loại bỏ từng thành phần")
    axis.grid(axis="y", alpha=0.22)
    figure.tight_layout()
    figure.savefig(OUT / "exp4_ablation_gap.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    sources = []
    for variant in VARIANTS:
        source = _latest_all_runs(variant)
        if source is None:
            print(f"[missing] {variant}")
            continue
        frame = _prepare(pd.read_csv(source, low_memory=False), variant, source)
        frames.append(frame)
        sources.append({"variant": variant, "source_file": source.as_posix(), "rows": len(frame)})
    if not frames:
        raise SystemExit(f"No Experiment-4 ablation results found below {ROOT}")

    runs = pd.concat(frames, ignore_index=True)
    summary = _summarize(runs, ["variant"])
    dataset_summary = _summarize(runs, ["variant", "dataset"])
    normalized = _normalized_summary(dataset_summary)
    paired = _paired_tests(runs)

    pd.DataFrame(sources).to_csv(OUT / "selected_sources.csv", index=False)
    runs.to_csv(OUT / "all_runs.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    dataset_summary.to_csv(OUT / "summary_by_dataset.csv", index=False)
    normalized.to_csv(OUT / "normalized_gap_summary.csv", index=False)
    paired.to_csv(OUT / "paired_wilcoxon_vs_full.csv", index=False)
    _plot(normalized)

    print(summary.to_string(index=False))
    if not normalized.empty:
        print("\nNormalized per-dataset gaps against full:")
        print(normalized.to_string(index=False))
    if not paired.empty:
        print("\nPaired comparisons against full:")
        print(paired.to_string(index=False))
    print(f"\nWrote Experiment-4 ablation summary: {OUT}")


if __name__ == "__main__":
    main()
