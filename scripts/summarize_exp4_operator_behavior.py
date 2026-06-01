from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXP3_ROOT = Path("results/paper_experiments/exp3_quality")
OUT = Path("results/paper_experiments/exp4_operator_behavior")
ACTION_LABELS = {
    "load_balanced": "Cân bằng tải",
    "route": "Tuyến yếu",
    "bad_edge": "Cạnh chi phí cao",
    "shaw": "Liên quan Shaw",
    "neighbor_graph": "Đồ thị láng giềng",
    "tw_conflict": "Xung đột thời gian",
    "boundary": "Biên không gian",
    "random": "Ngẫu nhiên",
    "feas_repair": "Sửa khả thi",
}
PHASE_LABELS = {
    0: "0--25%",
    1: "25--50%",
    2: "50--75%",
    3: "75--100%",
}
REQUIRED_COLUMNS = {
    "iteration",
    "state",
    "stagnation",
    "consolidation_state",
    "pressure_state",
    "action_name",
    "reward",
    "accepted",
    "candidate_feasible",
    "improved_best",
    "best_delta",
    "vessel_drop",
    "infeasible_bridge_accepted",
    "bridge_recovered",
    "mode",
}
RL_SLUGS = ("alns_q", "rl_online_learning")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize Experiment-3 RL operator logs for Experiment 4."
    )
    parser.add_argument(
        "--max-histories",
        type=int,
        default=0,
        help="Process at most this many histories. Use only for smoke testing.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUT),
        help="Output directory. Override this for smoke testing.",
    )
    return parser.parse_args()


def _latest_rl_run_roots() -> list[Path]:
    sequential_roots = []
    for slug in RL_SLUGS:
        sequential_roots.extend((EXP3_ROOT / "sequential" / slug).glob("run_*"))
    sequential_roots = sorted(sequential_roots, key=lambda path: path.name)
    if sequential_roots:
        return [sequential_roots[-1]]

    latest = []
    for chunk in sorted(EXP3_ROOT.glob("chunk_*_of_*")):
        roots = []
        for slug in RL_SLUGS:
            roots.extend((chunk / slug).glob("run_*"))
        roots = sorted(roots, key=lambda path: path.name)
        if roots:
            latest.append(roots[-1])
    return latest


def _histories() -> list[Path]:
    paths = []
    for root in _latest_rl_run_roots():
        for slug in RL_SLUGS:
            for path in root.glob(f"{slug}/per_run/**/cost_history.csv"):
                paths.append(path)
    return sorted(paths)


def _truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(("true", "1", "yes"))


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(frame[name], errors="coerce").fillna(0.0)


def _action_group(name: str) -> str:
    return str(name).split("+", 1)[0]


def _state_label(row: pd.Series) -> str:
    return (
        f"s{int(row['stagnation_state'])}"
        f"-c{int(row['consolidation_state'])}"
        f"-p{int(row['pressure_state'])}"
    )


def _summarize_history(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(path, usecols=lambda name: name in REQUIRED_COLUMNS, low_memory=False)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing columns in {path}: {sorted(missing)}")
    if frame.empty:
        return (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

    frame["action_group"] = frame["action_name"].map(_action_group)
    frame["accepted_int"] = _truthy(frame["accepted"]).astype(int)
    frame["candidate_feasible_int"] = _truthy(frame["candidate_feasible"]).astype(int)
    frame["improved_best_int"] = _truthy(frame["improved_best"]).astype(int)
    frame["vessel_drop_int"] = _truthy(frame["vessel_drop"]).astype(int)
    frame["bridge_accepted_int"] = _truthy(frame["infeasible_bridge_accepted"]).astype(int)
    frame["bridge_recovered_int"] = _truthy(frame["bridge_recovered"]).astype(int)
    frame["reward_value"] = _numeric(frame, "reward")
    frame["best_delta_value"] = _numeric(frame, "best_delta")
    frame["stagnation_state"] = (_numeric(frame, "state").astype(int) // 9).astype(int)
    frame["consolidation_state"] = _numeric(frame, "consolidation_state").astype(int)
    frame["pressure_state"] = _numeric(frame, "pressure_state").astype(int)
    frame["state_label"] = frame.apply(_state_label, axis=1)
    iteration = _numeric(frame, "iteration")
    denominator = max(float(iteration.max()) + 1.0, 1.0)
    frame["phase"] = np.minimum((iteration / denominator * 4).astype(int), 3)

    metrics = {
        "attempts": ("action_name", "size"),
        "accepted": ("accepted_int", "sum"),
        "candidate_feasible": ("candidate_feasible_int", "sum"),
        "improved_best": ("improved_best_int", "sum"),
        "vessel_drop": ("vessel_drop_int", "sum"),
        "bridge_accepted": ("bridge_accepted_int", "sum"),
        "bridge_recovered": ("bridge_recovered_int", "sum"),
        "reward_sum": ("reward_value", "sum"),
        "best_delta_sum": ("best_delta_value", "sum"),
    }
    action = frame.groupby("action_group", as_index=False).agg(**metrics)
    state = frame.groupby(["state_label", "action_group"], as_index=False).agg(**metrics)
    phase = frame.groupby(["phase", "action_group"], as_index=False).agg(**metrics)
    mode = frame.groupby("mode", as_index=False).agg(**metrics)
    return action, state, phase, mode


def _combine(frames: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    metric_columns = [column for column in combined.columns if column not in keys]
    combined = combined.groupby(keys, as_index=False)[metric_columns].sum()
    combined["accepted_rate"] = combined["accepted"] / combined["attempts"]
    combined["feasible_rate"] = combined["candidate_feasible"] / combined["attempts"]
    combined["best_improve_rate"] = combined["improved_best"] / combined["attempts"]
    combined["mean_reward"] = combined["reward_sum"] / combined["attempts"]
    combined["mean_best_delta"] = combined["best_delta_sum"] / combined["attempts"]
    combined["bridge_recovery_rate"] = (
        combined["bridge_recovered"] / combined["bridge_accepted"].clip(lower=1)
    )
    return combined


def _plot_state_heatmap(state: pd.DataFrame) -> None:
    pivot = state.pivot(index="state_label", columns="action_group", values="attempts").fillna(0)
    pivot = pivot.sort_index()
    pivot = pivot.div(pivot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    figure, axis = plt.subplots(figsize=(12.5, max(5.8, 0.27 * len(pivot))))
    image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="YlGnBu", vmin=0)
    axis.set_xticks(
        np.arange(len(pivot.columns)),
        [ACTION_LABELS.get(name, name) for name in pivot.columns],
        rotation=35,
        ha="right",
    )
    axis.set_yticks(np.arange(len(pivot.index)), pivot.index)
    axis.set_xlabel("Nhóm toán tử phá hủy")
    axis.set_ylabel("Trạng thái (đình trệ--gọn tuyến--áp lực)")
    axis.set_title("Tỷ lệ lựa chọn nhóm toán tử theo trạng thái tìm kiếm")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Tỷ lệ lựa chọn trong trạng thái (%)")
    figure.tight_layout()
    figure.savefig(OUT / "exp4_operator_state_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_phase_distribution(phase: pd.DataFrame) -> None:
    pivot = phase.pivot(index="phase", columns="action_group", values="attempts").fillna(0)
    pivot = pivot.reindex([0, 1, 2, 3], fill_value=0)
    pivot = pivot.div(pivot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    figure, axis = plt.subplots(figsize=(10.5, 5.0))
    bottom = np.zeros(len(pivot))
    for action_group in pivot.columns:
        values = pivot[action_group].to_numpy()
        axis.bar(
            np.arange(len(pivot)),
            values,
            bottom=bottom,
            label=ACTION_LABELS.get(action_group, action_group),
        )
        bottom += values
    axis.set_xticks(np.arange(len(pivot)), [PHASE_LABELS[index] for index in pivot.index])
    axis.set_xlabel("Giai đoạn tìm kiếm")
    axis.set_ylabel("Tỷ lệ lựa chọn (%)")
    axis.set_title("Phân bố nhóm toán tử theo tiến độ tìm kiếm")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    axis.grid(axis="y", alpha=0.20)
    figure.tight_layout()
    figure.savefig(OUT / "exp4_operator_phase_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_action_effectiveness(action: pd.DataFrame) -> None:
    selected = action.sort_values("best_improve_rate", ascending=True)
    figure, axis = plt.subplots(figsize=(9.2, 5.4))
    positions = np.arange(len(selected))
    values = selected["best_improve_rate"].to_numpy() * 100
    bars = axis.barh(positions, values, color="#2A8C6A")
    for bar, attempts in zip(bars, selected["attempts"]):
        axis.annotate(
            f"n={int(attempts)}",
            (bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    axis.set_yticks(
        positions,
        [ACTION_LABELS.get(name, name) for name in selected["action_group"]],
    )
    axis.set_xlabel("Tỷ lệ tạo nghiệm khả thi tốt nhất mới (%)")
    axis.set_title("Hiệu quả của các nhóm toán tử")
    axis.grid(axis="x", alpha=0.22)
    figure.tight_layout()
    figure.savefig(OUT / "exp4_operator_effectiveness.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    global OUT
    args = parse_args()
    OUT = Path(args.output_dir)
    histories = _histories()
    if args.max_histories > 0:
        histories = histories[: args.max_histories]
    if not histories:
        raise SystemExit(f"No RL cost histories found below {EXP3_ROOT}")

    action_parts = []
    state_parts = []
    phase_parts = []
    mode_parts = []
    for index, path in enumerate(histories, start=1):
        action, state, phase, mode = _summarize_history(path)
        action_parts.append(action)
        state_parts.append(state)
        phase_parts.append(phase)
        mode_parts.append(mode)
        if index % 25 == 0 or index == len(histories):
            print(f"Processed {index}/{len(histories)} histories")

    OUT.mkdir(parents=True, exist_ok=True)
    action = _combine(action_parts, ["action_group"])
    state = _combine(state_parts, ["state_label", "action_group"])
    phase = _combine(phase_parts, ["phase", "action_group"])
    mode = _combine(mode_parts, ["mode"])
    bridge = pd.DataFrame(
        [
            {
                "histories": len(histories),
                "attempts": int(action["attempts"].sum()),
                "bridge_accepted": int(action["bridge_accepted"].sum()),
                "bridge_recovered": int(action["bridge_recovered"].sum()),
                "bridge_recovery_rate": (
                    float(action["bridge_recovered"].sum())
                    / max(1, int(action["bridge_accepted"].sum()))
                ),
                "includes_200_node_histories": True,
            }
        ]
    )
    action.to_csv(OUT / "operator_summary.csv", index=False)
    state.to_csv(OUT / "operator_by_state.csv", index=False)
    phase.to_csv(OUT / "operator_by_phase.csv", index=False)
    mode.to_csv(OUT / "selection_mode_summary.csv", index=False)
    bridge.to_csv(OUT / "bridge_summary.csv", index=False)
    pd.DataFrame({"history_file": [path.as_posix() for path in histories]}).to_csv(
        OUT / "selected_histories.csv", index=False
    )
    _plot_state_heatmap(state)
    _plot_phase_distribution(phase)
    _plot_action_effectiveness(action)
    print(f"Wrote Experiment-4 operator behavior summary: {OUT}")
    print(bridge.to_string(index=False))


if __name__ == "__main__":
    main()
