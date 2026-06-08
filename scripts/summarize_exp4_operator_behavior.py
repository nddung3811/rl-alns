from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXP3_ROOT = Path("results/paper_experiments/exp3_time_budget")
LEGACY_EXP3_ROOT = Path("results/paper_experiments/exp3_quality")
OUT = Path("results/paper_experiments/exp4_operator_behavior")
RL_SLUGS = ("alns_q", "rl_online_learning")
ACTION_LABELS = {
    "load_balanced": "C\u00e2n b\u1eb1ng t\u1ea3i",
    "route": "Tuy\u1ebfn y\u1ebfu",
    "bad_edge": "C\u1ea1nh chi ph\u00ed cao",
    "shaw": "Li\u00ean quan Shaw",
    "neighbor_graph": "\u0110\u1ed3 th\u1ecb l\u00e1ng gi\u1ec1ng",
    "tw_conflict": "Xung \u0111\u1ed9t th\u1eddi gian",
    "boundary": "Bi\u00ean kh\u00f4ng gian",
    "random": "Ng\u1eabu nhi\u00ean",
    "feas_repair": "S\u1eeda kh\u1ea3 thi",
}
ACTION_COLORS = {
    "bad_edge": "#4C78A8",
    "boundary": "#72B7B2",
    "feas_repair": "#59A14F",
    "load_balanced": "#EDC948",
    "neighbor_graph": "#B07AA1",
    "random": "#9D755D",
    "route": "#F28E2B",
    "shaw": "#BAB0AC",
    "tw_conflict": "#E15759",
}
PHASE_LABELS = {
    0: "0-25%",
    1: "25-50%",
    2: "50-75%",
    3: "75-100%",
}
REQUIRED_COLUMNS = {
    "action_name",
    "phase",
    "mode",
    "selected_count",
    "accepted_count",
    "candidate_feasible_count",
    "best_improve_count",
    "vessel_drop_count",
    "bridge_accepted_count",
    "bridge_recovered_count",
    "reward_sum",
    "best_delta_sum",
}
OPTIONAL_COLUMNS = {
    "state",
    "stagnation_state",
    "consolidation_state",
    "pressure_state",
    "current_improve_count",
    "delta_cost_sum",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize RL operator-selection statistics for Experiment 4."
    )
    parser.add_argument(
        "--root",
        default=str(EXP3_ROOT),
        help="Experiment root containing per-run operator_stats.csv files.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Process at most this many operator-stat files. Use only for smoke testing.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUT),
        help="Output directory. Override this for smoke testing.",
    )
    return parser.parse_args()


def _latest_run_roots(root: Path) -> list[Path]:
    sequential_roots = []
    for slug in RL_SLUGS:
        sequential_roots.extend((root / "sequential" / slug).glob("run_*"))
    sequential_roots = sorted(sequential_roots, key=lambda path: path.name)
    if sequential_roots:
        return [sequential_roots[-1]]

    direct_roots = []
    for slug in RL_SLUGS:
        direct_roots.extend((root / slug).glob("run_*"))
    direct_roots = sorted(direct_roots, key=lambda path: path.name)
    if direct_roots:
        return [direct_roots[-1]]

    root_runs = sorted(root.glob("run_*"), key=lambda path: path.name)
    if root_runs:
        return [root_runs[-1]]

    chunk_roots = []
    for chunk in sorted(root.glob("chunk_*_of_*")):
        roots = []
        for slug in RL_SLUGS:
            roots.extend((chunk / slug).glob("run_*"))
        roots = sorted(roots, key=lambda path: path.name)
        if roots:
            chunk_roots.append(roots[-1])
    return chunk_roots


def _stat_files(root: Path) -> list[Path]:
    paths = []
    for run_root in _latest_run_roots(root):
        paths.extend(run_root.glob("**/operator_stats.csv"))
    if paths:
        return sorted(paths)
    return sorted(root.glob("**/operator_stats.csv"))


def _load_stats(paths: list[Path]) -> pd.DataFrame:
    frames = []
    columns = REQUIRED_COLUMNS | OPTIONAL_COLUMNS
    for path in paths:
        frame = pd.read_csv(path, usecols=lambda name: name in columns, low_memory=False)
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise RuntimeError(f"Missing columns in {path}: {sorted(missing)}")
        frame["source_file"] = path.as_posix()
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    for column in REQUIRED_COLUMNS | OPTIONAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0
    return frame


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(frame[name], errors="coerce").fillna(0.0)


def _action_group(name: str) -> str:
    return str(name).split("+", 1)[0]


def _state_label(frame: pd.DataFrame) -> pd.Series:
    return (
        "s" + _numeric(frame, "stagnation_state").astype(int).astype(str)
        + "-c" + _numeric(frame, "consolidation_state").astype(int).astype(str)
        + "-p" + _numeric(frame, "pressure_state").astype(int).astype(str)
    )


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["action_group"] = frame["action_name"].map(_action_group)
    frame["phase"] = _numeric(frame, "phase").astype(int).clip(0, 3)
    frame["state_label"] = _state_label(frame)
    numeric_columns = [
        "selected_count",
        "accepted_count",
        "candidate_feasible_count",
        "current_improve_count",
        "best_improve_count",
        "vessel_drop_count",
        "bridge_accepted_count",
        "bridge_recovered_count",
        "reward_sum",
        "delta_cost_sum",
        "best_delta_sum",
    ]
    for column in numeric_columns:
        frame[column] = _numeric(frame, column)
    return frame


def _combine(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    metrics = {
        "attempts": ("selected_count", "sum"),
        "accepted": ("accepted_count", "sum"),
        "candidate_feasible": ("candidate_feasible_count", "sum"),
        "current_improved": ("current_improve_count", "sum"),
        "improved_best": ("best_improve_count", "sum"),
        "vessel_drop": ("vessel_drop_count", "sum"),
        "bridge_accepted": ("bridge_accepted_count", "sum"),
        "bridge_recovered": ("bridge_recovered_count", "sum"),
        "reward_sum": ("reward_sum", "sum"),
        "delta_cost_sum": ("delta_cost_sum", "sum"),
        "best_delta_sum": ("best_delta_sum", "sum"),
    }
    grouped = frame.groupby(keys, as_index=False).agg(**metrics)
    attempts = grouped["attempts"].clip(lower=1)
    grouped["accepted_rate"] = grouped["accepted"] / attempts
    grouped["feasible_rate"] = grouped["candidate_feasible"] / attempts
    grouped["current_improve_rate"] = grouped["current_improved"] / attempts
    grouped["best_improve_rate"] = grouped["improved_best"] / attempts
    grouped["mean_reward"] = grouped["reward_sum"] / attempts
    grouped["mean_delta_cost"] = grouped["delta_cost_sum"] / attempts
    grouped["mean_best_delta"] = grouped["best_delta_sum"] / attempts
    grouped["bridge_recovery_rate"] = grouped["bridge_recovered"] / grouped["bridge_accepted"].clip(lower=1)
    return grouped


def _plot_state_heatmap(state: pd.DataFrame, output_dir: Path) -> None:
    pivot = state.pivot(index="state_label", columns="action_group", values="attempts").fillna(0)
    pivot = pivot.sort_index()
    pivot = pivot.div(pivot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    columns = sorted(pivot.columns, key=lambda name: ACTION_LABELS.get(name, name))
    pivot = pivot[columns]
    figure, axis = plt.subplots(figsize=(11.2, max(5.6, 0.25 * len(pivot))))
    image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="YlGnBu", vmin=0)
    axis.set_xticks(np.arange(len(pivot.columns)), [ACTION_LABELS.get(name, name) for name in pivot.columns], rotation=32, ha="right", fontsize=8)
    axis.set_yticks(np.arange(len(pivot.index)), pivot.index, fontsize=8)
    axis.set_xlabel("Nh\u00f3m to\u00e1n t\u1eed ph\u00e1 h\u1ee7y")
    axis.set_ylabel("Tr\u1ea1ng th\u00e1i (\u0111\u00ecnh tr\u1ec7 - g\u1ecdn tuy\u1ebfn - \u00e1p l\u1ef1c)")
    axis.set_title("T\u1ef7 l\u1ec7 l\u1ef1a ch\u1ecdn nh\u00f3m to\u00e1n t\u1eed theo tr\u1ea1ng th\u00e1i t\u00ecm ki\u1ebfm")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("T\u1ef7 l\u1ec7 l\u1ef1a ch\u1ecdn trong tr\u1ea1ng th\u00e1i (%)")
    figure.tight_layout()
    figure.savefig(output_dir / "exp4_operator_state_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_phase_distribution(phase: pd.DataFrame, output_dir: Path) -> None:
    pivot = phase.pivot(index="phase", columns="action_group", values="attempts").fillna(0)
    pivot = pivot.reindex([0, 1, 2, 3], fill_value=0)
    columns = sorted(pivot.columns, key=lambda name: ACTION_LABELS.get(name, name))
    pivot = pivot[columns]
    pivot = pivot.div(pivot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    figure, axis = plt.subplots(figsize=(10.2, 5.0))
    bottom = np.zeros(len(pivot))
    for action_group in pivot.columns:
        values = pivot[action_group].to_numpy()
        axis.bar(np.arange(len(pivot)), values, bottom=bottom, label=ACTION_LABELS.get(action_group, action_group), color=ACTION_COLORS.get(action_group, "#999999"), edgecolor="white", linewidth=0.35)
        bottom += values
    axis.set_xticks(np.arange(len(pivot)), [PHASE_LABELS[index] for index in pivot.index])
    axis.set_xlabel("Giai \u0111o\u1ea1n t\u00ecm ki\u1ebfm")
    axis.set_ylabel("T\u1ef7 l\u1ec7 l\u1ef1a ch\u1ecdn (%)")
    axis.set_title("Ph\u00e2n b\u1ed5 nh\u00f3m to\u00e1n t\u1eed theo ti\u1ebfn \u0111\u1ed9 t\u00ecm ki\u1ebfm")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    axis.grid(axis="y", alpha=0.18)
    figure.tight_layout()
    figure.savefig(output_dir / "exp4_operator_phase_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_action_effectiveness(action: pd.DataFrame, output_dir: Path) -> None:
    selected = action.sort_values("best_improve_rate", ascending=True)
    figure, axis = plt.subplots(figsize=(8.8, 5.2))
    positions = np.arange(len(selected))
    values = selected["best_improve_rate"].to_numpy() * 100
    bars = axis.barh(positions, values, color="#2A8C6A", alpha=0.92)
    for bar, attempts in zip(bars, selected["attempts"]):
        axis.annotate(f"n={int(attempts)}", (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color="#333333")
    axis.set_yticks(positions, [ACTION_LABELS.get(name, name) for name in selected["action_group"]])
    axis.set_xlabel("T\u1ef7 l\u1ec7 t\u1ea1o nghi\u1ec7m kh\u1ea3 thi t\u1ed1t nh\u1ea5t m\u1edbi (%)")
    axis.set_title("Hi\u1ec7u qu\u1ea3 c\u1ee7a c\u00e1c nh\u00f3m to\u00e1n t\u1eed")
    axis.grid(axis="x", alpha=0.20)
    figure.tight_layout()
    figure.savefig(output_dir / "exp4_operator_effectiveness.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir)
    paths = _stat_files(root)
    if not paths and root == EXP3_ROOT:
        paths = _stat_files(LEGACY_EXP3_ROOT)
    if args.max_files > 0:
        paths = paths[: args.max_files]
    if not paths:
        raise SystemExit(f"No RL operator_stats.csv files found below {root}")

    frame = _prepare(_load_stats(paths))
    output_dir.mkdir(parents=True, exist_ok=True)
    action = _combine(frame, ["action_group"])
    state = _combine(frame, ["state_label", "action_group"])
    phase = _combine(frame, ["phase", "action_group"])
    mode = _combine(frame, ["mode"])
    bridge = pd.DataFrame(
        [
            {
                "files": len(paths),
                "attempts": int(action["attempts"].sum()),
                "bridge_accepted": int(action["bridge_accepted"].sum()),
                "bridge_recovered": int(action["bridge_recovered"].sum()),
                "bridge_recovery_rate": (
                    float(action["bridge_recovered"].sum())
                    / max(1, int(action["bridge_accepted"].sum()))
                ),
                "full_counts": True,
            }
        ]
    )
    action.to_csv(output_dir / "operator_summary.csv", index=False)
    state.to_csv(output_dir / "operator_by_state.csv", index=False)
    phase.to_csv(output_dir / "operator_by_phase.csv", index=False)
    mode.to_csv(output_dir / "selection_mode_summary.csv", index=False)
    bridge.to_csv(output_dir / "bridge_summary.csv", index=False)
    pd.DataFrame({"file": [path.as_posix() for path in paths]}).to_csv(
        output_dir / "selected_operator_stats.csv", index=False
    )
    _plot_state_heatmap(state, output_dir)
    _plot_phase_distribution(phase, output_dir)
    _plot_action_effectiveness(action, output_dir)
    print(f"Wrote Experiment-4 operator behavior summary: {output_dir}")
    print(bridge.to_string(index=False))


if __name__ == "__main__":
    main()
