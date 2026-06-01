from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results/paper_experiments")
SUMMARY_DIR = ROOT / "summary"
ALGORITHM_ALIASES = {"RL-Online-Learning": "ALNS-Q"}


def _safe_float(value):
    try:
        return float(value)
    except Exception:
        return float("nan")


def _numeric_col(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df[column], errors="coerce")


def infer_config_name(experiment_path: str) -> str:
    parts = Path(str(experiment_path)).parts
    if not parts:
        return ""
    if parts[0] in {"exp1_tuning", "exp1_confirm", "exp1_confirm_calibration"} and len(parts) >= 2:
        return parts[1]
    if parts[0] == "exp4_fleet" and len(parts) >= 2:
        return parts[1]
    return parts[-2] if len(parts) >= 2 and parts[-1].startswith("run_") else parts[-1]


def read_all_runs() -> pd.DataFrame:
    frames = []
    for path in sorted(ROOT.glob("**/all_runs.csv")):
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            print(f"[skip] {path}: {exc}")
            continue
        rel = path.relative_to(ROOT)
        parts = rel.parts
        df["experiment_path"] = str(rel.parent)
        df["experiment"] = parts[0] if parts else ""
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    runs = pd.concat(frames, ignore_index=True)
    runs["algorithm"] = runs["algorithm"].replace(ALGORITHM_ALIASES)
    return runs


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["final_cost_num"] = _numeric_col(df, "final_cost")
    df["execution_time_num"] = _numeric_col(df, "execution_time")
    df["used_vessels_num"] = _numeric_col(df, "used_vessels")
    df["capacity_violation_num"] = _numeric_col(df, "total_capacity_violation").fillna(0.0)
    df["fuel_violation_num"] = _numeric_col(df, "total_fuel_violation").fillna(0.0)
    df["tw_violation_num"] = _numeric_col(df, "total_tw_violation_h").fillna(0.0)
    numeric_cols = [
        "final_cost_num",
        "execution_time_num",
        "used_vessels_num",
        "capacity_violation_num",
        "fuel_violation_num",
        "tw_violation_num",
    ]
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    feasible = df["feasible"].astype(str).str.lower().isin(["true", "1", "yes"])
    df["feasible_bool"] = (
        feasible
        & (df["capacity_violation_num"] <= 1e-9)
        & (df["fuel_violation_num"] <= 1e-9)
        & (df["tw_violation_num"] <= 1e-9)
    )

    group_cols = ["experiment", "experiment_path", "dataset", "algorithm"]
    rows = []
    for key, g in df.groupby(group_cols, dropna=False):
        gf = g[g["feasible_bool"]]
        cost_source = gf if not gf.empty else g
        rows.append({
            "experiment": key[0],
            "experiment_path": key[1],
            "config": infer_config_name(key[1]),
            "dataset": key[2],
            "algorithm": key[3],
            "runs": len(g),
            "feasible_runs": int(g["feasible_bool"].sum()),
            "feasible_rate": int(g["feasible_bool"].sum()) / max(1, len(g)),
            "best_cost": cost_source["final_cost_num"].min(),
            "mean_cost": cost_source["final_cost_num"].mean(),
            "std_cost": cost_source["final_cost_num"].std(ddof=0),
            "mean_time_s": g["execution_time_num"].mean(),
            "mean_used_vessels": cost_source["used_vessels_num"].mean(),
            "mean_capacity_violation": g["capacity_violation_num"].mean(),
            "mean_fuel_violation": g["fuel_violation_num"].mean(),
            "mean_tw_violation_h": g["tw_violation_num"].mean(),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out

    best_by_dataset = out.groupby(["experiment", "dataset"])["best_cost"].transform("min")
    out["gap_to_best_pct"] = (out["mean_cost"] - best_by_dataset) / best_by_dataset * 100.0
    out["relative_std_pct"] = out["std_cost"] / out["mean_cost"] * 100.0
    return out.sort_values(["experiment", "dataset", "algorithm", "experiment_path"])


def build_exp1_ranking(summary: pd.DataFrame) -> pd.DataFrame:
    exp1 = summary[
        summary["experiment"].isin(["exp1_tuning", "exp1_confirm", "exp1_confirm_calibration"])
    ].copy()
    if exp1.empty:
        return exp1

    rows = []
    for (experiment, config), g in exp1.groupby(["experiment", "config"], dropna=False):
        rows.append({
            "experiment": experiment,
            "config": config,
            "datasets": g["dataset"].nunique(),
            "runs": int(g["runs"].sum()),
            "feasible_runs": int(g["feasible_runs"].sum()),
            "feasible_rate": g["feasible_runs"].sum() / max(1, g["runs"].sum()),
            "mean_gap_pct": g["gap_to_best_pct"].mean(),
            "mean_relative_std_pct": g["relative_std_pct"].mean(),
            "mean_time_s": g["mean_time_s"].mean(),
            "mean_used_vessels": g["mean_used_vessels"].mean(),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # Absolute costs from different instances are not comparable. Rank
    # configurations by normalized per-instance gaps and relative variability.
    grouped = out.groupby("experiment", dropna=False)
    out["rank_feasible"] = grouped["feasible_rate"].rank(ascending=False, method="min")
    out["rank_gap"] = grouped["mean_gap_pct"].rank(ascending=True, method="min")
    out["rank_stability"] = grouped["mean_relative_std_pct"].rank(ascending=True, method="min")
    out["rank_time"] = grouped["mean_time_s"].rank(ascending=True, method="min")
    out["selection_score"] = (
        3.0 * out["rank_feasible"]
        + 3.0 * out["rank_gap"]
        + 1.0 * out["rank_stability"]
        + 0.5 * out["rank_time"]
    )
    return out.sort_values(["experiment", "selection_score", "mean_gap_pct", "mean_relative_std_pct"])


def build_quality_table(summary: pd.DataFrame) -> pd.DataFrame:
    quality = summary[
        summary["experiment"].isin(["exp2_convergence", "exp3_quality", "exp4_fleet"])
        | summary["experiment"].str.startswith("exp2_convergence_")
        | summary["experiment"].str.startswith("exp3_quality_")
        | summary["experiment"].str.startswith("exp4_fleet_")
    ].copy()
    if quality.empty:
        return quality
    cols = [
        "experiment",
        "config",
        "dataset",
        "algorithm",
        "runs",
        "feasible_runs",
        "feasible_rate",
        "best_cost",
        "mean_cost",
        "std_cost",
        "gap_to_best_pct",
        "mean_used_vessels",
        "mean_capacity_violation",
        "mean_fuel_violation",
        "mean_tw_violation_h",
        "mean_time_s",
    ]
    return quality[cols].sort_values(["experiment", "dataset", "algorithm", "config"])


def write_latex_table(df: pd.DataFrame, path: Path, columns: list[str], caption: str, label: str) -> None:
    if df.empty:
        return
    table = df[columns].copy()
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    latex = table.to_latex(index=False, escape=True, caption=caption, label=label)
    path.write_text(latex, encoding="utf-8")


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = read_all_runs()
    if all_runs.empty:
        print(f"No all_runs.csv files found under {ROOT}")
        return

    all_runs_path = SUMMARY_DIR / "all_paper_runs.csv"
    all_runs.to_csv(all_runs_path, index=False)

    summary = summarize(all_runs)
    summary_path = SUMMARY_DIR / "paper_experiment_summary.csv"
    summary.to_csv(summary_path, index=False)

    for experiment, g in summary.groupby("experiment"):
        out_path = SUMMARY_DIR / f"{experiment}_summary.csv"
        g.to_csv(out_path, index=False)

    exp1_rank = build_exp1_ranking(summary)
    if not exp1_rank.empty:
        for experiment, g in exp1_rank.groupby("experiment", dropna=False):
            exp_rank_path = SUMMARY_DIR / f"{experiment}_ranked.csv"
            g.to_csv(exp_rank_path, index=False)
            write_latex_table(
                g.head(10),
                SUMMARY_DIR / f"{experiment}_ranked_top10.tex",
                [
                    "config",
                    "feasible_rate",
                    "mean_gap_pct",
                    "mean_relative_std_pct",
                    "mean_time_s",
                    "selection_score",
                ],
                f"Top configurations in {experiment}.",
                f"tab:{experiment}",
            )
            print(f"Wrote {exp_rank_path}")

    quality_table = build_quality_table(summary)
    if not quality_table.empty:
        quality_path = SUMMARY_DIR / "main_quality_table.csv"
        quality_table.to_csv(quality_path, index=False)
        write_latex_table(
            quality_table,
            SUMMARY_DIR / "main_quality_table.tex",
            [
                "experiment",
                "dataset",
                "algorithm",
                "feasible_runs",
                "best_cost",
                "mean_cost",
                "std_cost",
                "gap_to_best_pct",
                "mean_time_s",
            ],
            "Summary of solution quality across paper experiments.",
            "tab:solution_quality",
        )
        print(f"Wrote {quality_path}")

    print(f"Wrote {all_runs_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
