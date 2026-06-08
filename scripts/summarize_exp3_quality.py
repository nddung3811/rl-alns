from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


ROOT = Path("results/paper_experiments/exp3_quality")
OUT = Path("results/paper_experiments/summary/exp3_operator_selection")
POLICIES = ("ALNS", "ALNS-Ada", "ALNS-Q")
POLICY_LABELS = {
    "ALNS": "Ng\u1eabu nhi\u00ean",
    "ALNS-Ada": "Roulette th\u00edch nghi",
    "ALNS-Q": "Q-learning theo tr\u1ea1ng th\u00e1i",
}
ALGORITHM_ALIASES = {"RL-Online-Learning": "ALNS-Q"}
SLUG_ALIASES = {"rl_online_learning": "alns_q"}
HISTORY_SLUG_TO_POLICY = {
    "alns": "ALNS",
    "alns_ada": "ALNS-Ada",
    "alns_q": "ALNS-Q",
    "rl_online_learning": "ALNS-Q",
}
EXPECTED_DATASETS = 24
RUNS_PER_DATASET = 10
DATASET_PATTERN = re.compile(
    r"marine_debris_(?P<size>\d+)_(?P<family>normal|heterogeneous|clustered_outliers)_(?P<instance>\d+)\.csv$"
)
FAMILY_LABELS = {
    "normal": "Ph\u00e2n b\u1ed1 th\u01b0\u1eddng",
    "heterogeneous": "Kh\u00f4ng \u0111\u1ed3ng nh\u1ea5t",
    "clustered_outliers": "Ph\u00e2n c\u1ee5m, ngo\u1ea1i lai",
}
FAMILY_SHORT = {
    "normal": "N",
    "heterogeneous": "H",
    "clustered_outliers": "C",
}
REPRESENTATIVE_DATASETS = (
    "test/50_heterogeneous/marine_debris_50_heterogeneous_02.csv",
    "test/70_heterogeneous/marine_debris_70_heterogeneous_02.csv",
    "test/100_heterogeneous/marine_debris_100_heterogeneous_02.csv",
    "test/200_heterogeneous/marine_debris_200_heterogeneous_02.csv",
)


def _canonical_slug(slug: str) -> str:
    return SLUG_ALIASES.get(slug, slug)


def _latest_source_files() -> list[Path]:
    sequential: dict[str, Path] = {}
    for path in ROOT.glob("sequential/*/run_*/all_runs.csv"):
        slug = _canonical_slug(path.parents[1].name)
        if slug not in sequential or path.parent.name > sequential[slug].parent.name:
            sequential[slug] = path

    chunked: dict[tuple[str, str], Path] = {}
    for path in ROOT.glob("chunk_*_of_*/*/run_*/all_runs.csv"):
        slug = _canonical_slug(path.parents[1].name)
        if slug in sequential:
            continue
        key = (path.parents[2].name, slug)
        if key not in chunked or path.parent.name > chunked[key].parent.name:
            chunked[key] = path
    return sorted([*sequential.values(), *chunked.values()])


def _dataset_metadata(dataset: str) -> dict[str, object]:
    match = DATASET_PATTERN.search(dataset.replace("\\", "/"))
    if not match:
        raise ValueError(f"Unsupported dataset name: {dataset}")
    size = int(match.group("size"))
    family = match.group("family")
    instance = int(match.group("instance"))
    return {
        "size": size,
        "family": family,
        "family_label": FAMILY_LABELS[family],
        "instance": instance,
        "instance_label": f"{size}-{FAMILY_SHORT[family]}-{instance:02d}",
    }


def _read_runs(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        try:
            frame = pd.read_csv(path)
        except Exception as exc:
            print(f"[skip] {path}: {exc}")
            continue
        frame["source_file"] = str(path)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()

    runs = pd.concat(frames, ignore_index=True)
    runs["dataset"] = runs["dataset"].astype(str).str.replace("\\", "/", regex=False)
    runs["algorithm"] = runs["algorithm"].replace(ALGORITHM_ALIASES)
    runs = runs[runs["algorithm"].isin(POLICIES)].copy()
    for column in (
        "final_cost",
        "execution_time",
        "used_vessels",
        "total_capacity_violation",
        "total_fuel_violation",
        "total_tw_violation_h",
    ):
        runs[column] = pd.to_numeric(runs[column], errors="coerce")

    feasible = runs["feasible"].astype(str).str.lower().isin(("true", "1", "yes"))
    runs["strict_feasible"] = (
        feasible
        & (runs["total_capacity_violation"].fillna(0.0) <= 1e-9)
        & (runs["total_fuel_violation"].fillna(0.0) <= 1e-9)
        & (runs["total_tw_violation_h"].fillna(0.0) <= 1e-9)
        & runs["final_cost"].notna()
        & np.isfinite(runs["final_cost"])
    )
    return runs


def _progress(runs: pd.DataFrame) -> pd.DataFrame:
    expected = EXPECTED_DATASETS * RUNS_PER_DATASET
    rows = []
    for policy in POLICIES:
        selected = runs[runs["algorithm"] == policy]
        rows.append(
            {
                "policy": policy,
                "rows": len(selected),
                "expected_rows": expected,
                "strict_feasible_rows": int(selected["strict_feasible"].sum()),
                "complete": len(selected) == expected,
            }
        )
    return pd.DataFrame(rows)


def _describe(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, policy), group in runs.groupby(["dataset", "algorithm"], dropna=False):
        meta = _dataset_metadata(dataset)
        feasible = group[group["strict_feasible"]]
        rows.append(
            {
                "dataset": dataset,
                **meta,
                "policy": policy,
                "policy_label": POLICY_LABELS[policy],
                "runs": len(group),
                "strict_feasible_runs": len(feasible),
                "best_cost": feasible["final_cost"].min(),
                "mean_cost": feasible["final_cost"].mean(),
                "std_cost": feasible["final_cost"].std(ddof=0),
                "mean_time_s": group["execution_time"].mean(),
                "mean_used_vessels": feasible["used_vessels"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["size", "family", "instance", "policy"])


def _quality_wide(summary: pd.DataFrame) -> pd.DataFrame:
    wide = summary.pivot(index=["dataset", "size", "family", "family_label", "instance", "instance_label"], columns="policy")
    wide.columns = [f"{policy}_{metric}" for metric, policy in wide.columns]
    return wide.reset_index().sort_values(["size", "family", "instance"])


def _safe_wilcoxon(left: pd.Series, right: pd.Series) -> tuple[float, float]:
    delta = left - right
    if np.allclose(delta.to_numpy(dtype=float), 0.0):
        return 0.0, 1.0
    statistic, p_value = wilcoxon(left, right, alternative="two-sided")
    return float(statistic), float(p_value)


def _holm_adjust(values: list[float]) -> list[float]:
    if not values:
        return []
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * float(values[index]))
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def _paired_comparison_by_instance(runs: pd.DataFrame) -> pd.DataFrame:
    feasible = runs[runs["strict_feasible"]].copy()
    rows = []
    for dataset, group in feasible.groupby("dataset"):
        if group.duplicated(["run_id", "algorithm"]).any():
            raise RuntimeError(f"Duplicate run_id/policy rows detected for {dataset}")
        wide = group.pivot(index="run_id", columns="algorithm", values="final_cost")
        meta = _dataset_metadata(dataset)
        for baseline in ("ALNS", "ALNS-Ada"):
            pair = wide[["ALNS-Q", baseline]].dropna()
            delta = pair["ALNS-Q"] - pair[baseline]
            relative_delta = delta / pair[baseline] * 100.0
            statistic, p_value = _safe_wilcoxon(pair["ALNS-Q"], pair[baseline])
            rows.append(
                {
                    "dataset": dataset,
                    **meta,
                    "proposed_policy": "ALNS-Q",
                    "baseline_policy": baseline,
                    "paired_runs": len(pair),
                    "mean_delta_q_minus_baseline": delta.mean(),
                    "median_delta_q_minus_baseline": delta.median(),
                    "mean_relative_delta_pct": relative_delta.mean(),
                    "q_better_runs": int((delta < 0).sum()),
                    "ties": int((delta == 0).sum()),
                    "q_worse_runs": int((delta > 0).sum()),
                    "wilcoxon_statistic": statistic,
                    "wilcoxon_two_sided_p_value": p_value,
                }
            )
    result = pd.DataFrame(rows)
    result["holm_adjusted_p_value"] = _holm_adjust(result["wilcoxon_two_sided_p_value"].tolist())
    return result.sort_values(["size", "family", "instance", "baseline_policy"])


def _instance_rank_table(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    means = summary.pivot(index="dataset", columns="policy", values="mean_cost")[list(POLICIES)]
    best = means.min(axis=1)
    gaps = means.subtract(best, axis=0).divide(best, axis=0) * 100.0
    ranks = means.rank(axis=1, ascending=True, method="average")
    rows = []
    for dataset in means.index:
        meta = _dataset_metadata(dataset)
        for policy in POLICIES:
            rows.append(
                {
                    "dataset": dataset,
                    **meta,
                    "policy": policy,
                    "mean_cost": means.loc[dataset, policy],
                    "relative_gap_to_instance_best_pct": gaps.loc[dataset, policy],
                    "rank": ranks.loc[dataset, policy],
                }
            )
    return pd.DataFrame(rows).sort_values(["size", "family", "instance", "policy"]), gaps


def _overall_instance_tests(gaps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    complete = gaps.dropna(subset=list(POLICIES))
    statistic, p_value = friedmanchisquare(*(complete[policy] for policy in POLICIES))
    friedman = pd.DataFrame(
        [
            {
                "instances": len(complete),
                "friedman_statistic": statistic,
                "friedman_p_value": p_value,
            }
        ]
    )

    rows = []
    for baseline in ("ALNS", "ALNS-Ada"):
        delta = complete["ALNS-Q"] - complete[baseline]
        statistic, pair_p = _safe_wilcoxon(complete["ALNS-Q"], complete[baseline])
        rows.append(
            {
                "proposed_policy": "ALNS-Q",
                "baseline_policy": baseline,
                "instances": len(delta),
                "mean_relative_gap_delta_pct": delta.mean(),
                "median_relative_gap_delta_pct": delta.median(),
                "q_better_instances": int((delta < 0).sum()),
                "ties": int((delta == 0).sum()),
                "q_worse_instances": int((delta > 0).sum()),
                "wilcoxon_statistic": statistic,
                "wilcoxon_two_sided_p_value": pair_p,
            }
        )
    posthoc = pd.DataFrame(rows)
    posthoc["holm_adjusted_p_value"] = _holm_adjust(posthoc["wilcoxon_two_sided_p_value"].tolist())
    return friedman, posthoc


def _plot_gap_heatmap(gaps: pd.DataFrame, path: Path) -> None:
    ordered = sorted(gaps.index, key=lambda dataset: (
        _dataset_metadata(dataset)["size"],
        _dataset_metadata(dataset)["family"],
        _dataset_metadata(dataset)["instance"],
    ))
    data = gaps.loc[ordered, list(POLICIES)].to_numpy(dtype=float)
    labels = [_dataset_metadata(dataset)["instance_label"] for dataset in ordered]
    fig, ax = plt.subplots(figsize=(8.0, 7.8))
    image = ax.imshow(data, cmap="Blues", aspect="auto", vmin=0.0)
    ax.set_xticks(range(len(POLICIES)), [POLICY_LABELS[p] for p in POLICIES])
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Ch\u00ednh s\u00e1ch ch\u1ecdn to\u00e1n t\u1eed")
    ax.set_ylabel("B\u1ed9 d\u1eef li\u1ec7u ki\u1ec3m th\u1eed")
    ax.set_title("\u0110\u1ed9 l\u1ec7ch chi ph\u00ed so v\u1edbi ch\u00ednh s\u00e1ch t\u1ed1t nh\u1ea5t tr\u00ean t\u1eebng b\u1ed9 d\u1eef li\u1ec7u")
    for boundary in (6, 12, 18):
        ax.axhline(boundary - 0.5, color="white", linewidth=2.0)
    for row in range(data.shape[0]):
        for column in range(data.shape[1]):
            value = data[row, column]
            if np.isfinite(value) and value >= 0.05:
                ax.text(column, row, f"{value:.2f}%", ha="center", va="center", fontsize=7, color="#1F2933")
    fig.colorbar(image, ax=ax, label="\u0110\u1ed9 l\u1ec7ch t\u01b0\u01a1ng \u0111\u1ed1i (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def _history_index(source_paths: list[Path]) -> dict[tuple[str, str], list[Path]]:
    index: dict[tuple[str, str], list[Path]] = {}
    for source in source_paths:
        for history in source.parent.glob("*/per_run/**/cost_history.csv"):
            relative = history.relative_to(source.parent)
            policy = HISTORY_SLUG_TO_POLICY.get(relative.parts[0])
            if not policy:
                continue
            dataset_slug = history.parent.parent.name.lower()
            index.setdefault((policy, dataset_slug), []).append(history)
    return index


def _mean_convergence(histories: list[Path], grid: np.ndarray) -> np.ndarray:
    aligned = []
    for path in histories:
        frame = pd.read_csv(path, usecols=["iteration", "best_cost"])
        frame["iteration"] = pd.to_numeric(frame["iteration"], errors="coerce")
        frame["best_cost"] = pd.to_numeric(frame["best_cost"], errors="coerce")
        frame = frame.dropna().sort_values("iteration").drop_duplicates("iteration", keep="last")
        if frame.empty:
            continue
        series = frame.set_index(frame["iteration"].astype(int))["best_cost"]
        aligned.append(series.reindex(grid, method="ffill").bfill().to_numpy(dtype=float))
    if not aligned:
        return np.full(len(grid), np.nan)
    return np.nanmean(np.vstack(aligned), axis=0)


def _plot_representative_convergence(source_paths: list[Path], path: Path) -> None:
    index = _history_index(source_paths)
    grid = np.arange(0, 20001, 500)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), sharex=True)
    colors = {"ALNS": "#4C78A8", "ALNS-Ada": "#D97732", "ALNS-Q": "#2A8C6A"}
    for ax, dataset in zip(axes.flat, REPRESENTATIVE_DATASETS):
        dataset_slug = _slugify(Path(dataset).with_suffix("").as_posix())
        for policy in POLICIES:
            histories = index.get((policy, dataset_slug), [])
            mean_curve = _mean_convergence(histories, grid)
            ax.plot(grid, mean_curve, label=POLICY_LABELS[policy], color=colors[policy], linewidth=1.8)
        meta = _dataset_metadata(dataset)
        ax.set_title(f"{meta['size']} \u0111i\u1ec3m - {meta['family_label']} - b\u1ed9 {meta['instance']:02d}")
        ax.grid(alpha=0.25)
        ax.ticklabel_format(style="plain", axis="y")
    for ax in axes[-1, :]:
        ax.set_xlabel("S\u1ed1 v\u00f2ng l\u1eb7p")
    for ax in axes[:, 0]:
        ax.set_ylabel("Chi ph\u00ed t\u1ed1t nh\u1ea5t trung b\u00ecnh")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("H\u1ed9i t\u1ee5 tr\u00ean c\u00e1c b\u1ed9 d\u1eef li\u1ec7u \u0111\u1ea1i di\u1ec7n c\u1ee7a Th\u1ef1c nghi\u1ec7m 3", y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _write_latex_instance_table(summary: pd.DataFrame, path: Path) -> None:
    means = summary.pivot(index="dataset", columns="policy", values="mean_cost")[list(POLICIES)]
    stds = summary.pivot(index="dataset", columns="policy", values="std_cost")[list(POLICIES)]
    ordered = sorted(means.index, key=lambda dataset: (
        _dataset_metadata(dataset)["size"],
        _dataset_metadata(dataset)["family"],
        _dataset_metadata(dataset)["instance"],
    ))
    lines = [
        r"\begin{longtable}{rllrrr}",
        r"\caption{Chi phí nghiệm theo từng bộ dữ liệu kiểm thử của Thực nghiệm 3.}\label{tab:exp3_by_instance}\\",
        r"\toprule",
        r"Quy mô & Nhóm & Bộ & ALNS & ALNS thích nghi & ALNS-Q \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Quy mô & Nhóm & Bộ & ALNS & ALNS thích nghi & ALNS-Q \\",
        r"\midrule",
        r"\endhead",
    ]
    for dataset in ordered:
        meta = _dataset_metadata(dataset)
        values = [
            f"{means.loc[dataset, policy]:.2f} $\\pm$ {stds.loc[dataset, policy]:.2f}"
            for policy in POLICIES
        ]
        lines.append(
            f"{meta['size']} & {meta['family_label']} & {meta['instance']:02d} & "
            + " & ".join(values)
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{longtable}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources = _latest_source_files()
    pd.DataFrame({"source_file": [str(path) for path in sources]}).to_csv(
        OUT / "selected_sources.csv", index=False
    )
    runs = _read_runs(sources)
    if runs.empty:
        raise SystemExit(f"No Experiment-3 all_runs.csv files found under {ROOT}")

    progress = _progress(runs)
    progress.to_csv(OUT / "progress.csv", index=False)
    summary = _describe(runs)
    summary.to_csv(OUT / "policy_quality_by_instance_long.csv", index=False)
    _quality_wide(summary).to_csv(OUT / "policy_quality_by_instance_wide.csv", index=False)
    _paired_comparison_by_instance(runs).to_csv(OUT / "paired_comparison_by_instance.csv", index=False)
    ranks, gaps = _instance_rank_table(summary)
    ranks.to_csv(OUT / "instance_level_policy_ranks.csv", index=False)
    friedman, posthoc = _overall_instance_tests(gaps)
    friedman.to_csv(OUT / "instance_level_friedman.csv", index=False)
    posthoc.to_csv(OUT / "instance_level_posthoc_wilcoxon_holm.csv", index=False)
    _plot_gap_heatmap(gaps, OUT / "exp3_relative_gap_heatmap.png")
    _plot_representative_convergence(sources, OUT / "exp3_representative_convergence.png")
    _write_latex_instance_table(summary, OUT / "exp3_policy_quality_by_instance.tex")

    print(progress.to_string(index=False))
    print("\nInstance-level Friedman test:")
    print(friedman.to_string(index=False))
    print("\nPost-hoc instance-level Wilcoxon tests:")
    print(posthoc.to_string(index=False))
    print(f"\nWrote Experiment-3 operator-selection summary to {OUT}")


if __name__ == "__main__":
    main()
