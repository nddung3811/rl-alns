import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_comparative_convergence(dataset_run_data, dataset_name, save_dir):
    """
    Generate comparative convergence plots (Iteration vs Best Cost) and (Time vs Best Cost).
    """
    sns.set_theme(style="darkgrid", context="paper")
    
    # Generate by iteration
    _plot_metric(dataset_run_data, dataset_name, save_dir, x_metric="iteration", x_label="Iteration", plot_mode="mean")
    _plot_metric(dataset_run_data, dataset_name, save_dir, x_metric="iteration", x_label="Iteration", plot_mode="best")
    
    # Generate by time
    _plot_metric(dataset_run_data, dataset_name, save_dir, x_metric="time_elapsed", x_label="Time Elapsed (s)", plot_mode="mean")
    _plot_metric(dataset_run_data, dataset_name, save_dir, x_metric="time_elapsed", x_label="Time Elapsed (s)", plot_mode="best")


def _plot_metric(dataset_run_data, dataset_name, save_dir, x_metric, x_label, plot_mode="mean"):
    plt.figure(figsize=(10, 6))

    algo_histories = {}
    algo_best_runs = {}
    for run_data in dataset_run_data:
        algo = run_data["algorithm"]
        cost_history = run_data["result"].get("cost_history", [])
        if not cost_history:
            continue
            
        run_best_costs = [
            item["best_cost"] if item["best_cost"] != float("inf") else np.nan 
            for item in cost_history
        ]
        
        run_x_vals = [
            item.get(x_metric, item.get("iteration")) # fallback to iteration if missing
            for item in cost_history
        ]

        if algo not in algo_histories:
            algo_histories[algo] = []
        algo_histories[algo].append((run_x_vals, run_best_costs))

        finite_best_costs = [value for value in run_best_costs if not np.isnan(value)]
        run_final_best = min(finite_best_costs) if finite_best_costs else np.inf
        current_best = algo_best_runs.get(algo)
        if current_best is None or run_final_best < current_best["final_best"]:
            algo_best_runs[algo] = {
                "x": run_x_vals,
                "y": run_best_costs,
                "final_best": run_final_best,
            }

    if not algo_histories:
        print(f"No cost_history found to plot {x_metric}.")
        return

    for algo, histories in algo_histories.items():
        # Because we want to plot mean and std dev smoothly across runs, we need a common x-axis.
        # This is easy for 'iteration' but tricky for 'time_elapsed' since they don't align.
        # We can interpolate them to a common grid for seamless mean/std calculation.
        
        all_x_flat = np.concatenate([h[0] for h in histories])
        if len(all_x_flat) == 0:
            continue
            
        min_x = np.nanmin(all_x_flat)
        max_x = np.nanmax(all_x_flat)
        
        # Create 500 linearly spaced points within the min/max x ranges for the common x-axis
        common_x = np.linspace(min_x, max_x, 500)
        interpolated_y = []
        
        for run_x, run_y in histories:
            # Drop nans before interpolating
            valid = ~np.isnan(run_y)
            if not np.any(valid):
                continue
            v_x = np.array(run_x)[valid]
            v_y = np.array(run_y)[valid]
            
            # Remove duplicated x values for interpolation (to avoid strictly increasing violations)
            v_x_unique, indices = np.unique(v_x, return_index=True)
            v_y_unique = v_y[indices]
            
            if len(v_x_unique) > 1:
                interp_y = np.interp(common_x, v_x_unique, v_y_unique)
                interpolated_y.append(interp_y)
                
        if not interpolated_y:
            continue

        histories_matrix = np.vstack(interpolated_y)
        
        with np.errstate(invalid='ignore'):
            mean_costs = np.nanmean(histories_matrix, axis=0)
            std_costs = np.nanstd(histories_matrix, axis=0)
        
        best_run = algo_best_runs.get(algo)
        if plot_mode == "mean":
            line, = plt.plot(common_x, mean_costs, label=f"{algo} (mean)", linewidth=2.0)
            
            if len(interpolated_y) > 1:
                plt.fill_between(
                    common_x, 
                    mean_costs - std_costs, 
                    mean_costs + std_costs, 
                    color=line.get_color(), 
                    alpha=0.2
                )
        elif best_run is not None:
            best_x = np.array(best_run["x"], dtype=float)
            best_y = np.array(best_run["y"], dtype=float)
            valid = ~np.isnan(best_y)
            if np.any(valid):
                plt.plot(
                    best_x[valid],
                    best_y[valid],
                    linestyle="-",
                    linewidth=2.2,
                    alpha=0.95,
                    label=f"{algo} (best run)",
                )

    mode_label = "Mean" if plot_mode == "mean" else "Best Run"
    plt.title(f"Convergence Plot ({mode_label}) - {dataset_name}", fontsize=14, pad=15)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel("Best Feasible Cost", fontsize=12)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    figure_dir = Path(save_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_stem = os.path.splitext(os.path.basename(dataset_name))[0]
    out_path = figure_dir / f"{dataset_stem}_convergence_{plot_mode}_by_{x_metric}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Convergence plot saved to: {out_path}")
