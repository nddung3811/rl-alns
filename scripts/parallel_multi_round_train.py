import os
import sys
import json
import math
import random
import multiprocessing as mp
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.utils.data_loader import MarineDataset
from src.algorithms.q_learning import ALNS_Q, QLearningOperatorSelector

def calculate_entropy(action_counts, total_actions):
    """Calculate Shannon entropy of the action distribution."""
    if total_actions == 0:
        return 0.0
    entropy = 0.0
    for count in action_counts.values():
        if count > 0:
            p = count / total_actions
            entropy -= p * math.log(p)
    return entropy

def worker_process(
    worker_id, round_idx, dataset_name, global_q_path,
    alpha, tau_start, init_temp, seed, iterations, output_dir
):
    print(f"[Worker {worker_id:02d}] R{round_idx} | DS: {dataset_name} | Seed: {seed} | alpha: {alpha} | tau: {tau_start:.2f} | T: {init_temp:.0f}")
    
    # Inject Diversity
    random.seed(seed)
    np.random.seed(seed)
    
    config.ALNS_Q_CONFIG["initial_temperature"] = init_temp
    config.Q_LEARNING_CONFIG["alpha"] = alpha
    
    dataset = MarineDataset(dataset_name)
    selector = QLearningOperatorSelector(
        alpha=alpha,
        tau_start=tau_start
    )
    
    # Load previous global Q-table
    if os.path.exists(global_q_path):
        selector.load(global_q_path)
        # Enforce current round's exploration parameters (do not inherit old tau)
        selector.alpha = alpha
        selector.tau_start = tau_start
        selector.tau = tau_start
        # Reset local visits tracking so we only merge THIS round's visits
        selector.visits.fill(0)
    
    # Run Search
    solver = ALNS_Q(dataset=dataset, selector=selector)
    result = solver.solve(iterations=iterations, learn=True)
    
    # Process Metrics for Policy Collapse filtering
    history = result["cost_history"]
    action_counts = {}
    total_actions = len(history)
    for row in history:
        act = row.get("action", "unknown")
        action_counts[act] = action_counts.get(act, 0) + 1
        
    entropy = calculate_entropy(action_counts, total_actions)
    max_freq = 0.0
    if total_actions > 0:
        max_freq = max(action_counts.values()) / total_actions
        
    # Persist Data
    q_out = os.path.join(output_dir, f"q_worker_{worker_id:02d}_round_{round_idx:02d}.npz")
    selector.save(q_out)
    
    metrics = {
        "worker_id": worker_id,
        "round": round_idx,
        "dataset": dataset_name,
        "seed": seed,
        "best_cost": result["final_cost"],
        "entropy": entropy,
        "max_freq": max_freq,
        "action_counts": action_counts,
        "q_out_path": q_out
    }
    
    metrics_out = os.path.join(output_dir, f"metrics_worker_{worker_id:02d}_round_{round_idx:02d}.json")
    with open(metrics_out, "w") as f:
        json.dump(metrics, f, indent=4)
        
    return metrics

def main():
    rounds = 7
    workers_per_round = 10
    iterations = 15000
    base_seed = 2026
    
    # Decay alpha by round
    alphas = [0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02]
    
    datasets = [
        "marine_debris_50_clustered_outliers_03.csv",
        "marine_debris_50_clustered_outliers_04.csv",
        "marine_debris_50_clustered_outliers_05.csv",
        "marine_debris_50_clustered_outliers_06.csv",
        "marine_debris_50_clustered_outliers_07.csv",
        "marine_debris_50_clustered_outliers_08.csv",
        "marine_debris_50_clustered_outliers_09.csv",
        "marine_debris_50_clustered_outliers_10.csv",
        # Reuse for worker 9 and 10 to get exactly 10 workers
        "marine_debris_50_clustered_outliers_03.csv",
        "marine_debris_50_clustered_outliers_04.csv"
    ]
    
    output_dir = "results/multi_round"
    os.makedirs(output_dir, exist_ok=True)
    
    global_q_path = os.path.join(output_dir, "global_Q_current.npz")
    # Clean start
    if os.path.exists(global_q_path):
        os.remove(global_q_path)
        
    print("="*60)
    print("  MULTI-ROUND PARALLEL SOFTMAX RL-ALNS")
    print("="*60)
        
    for r in range(1, rounds + 1):
        print(f"\n>>> === ROUND {r} / {rounds} ===")
        alpha = alphas[r - 1]
        
        # Use multiprocessing context
        ctx = mp.get_context('spawn')
        pool = ctx.Pool(workers_per_round)
        jobs = []
        
        for w in range(1, workers_per_round + 1):
            ds = datasets[w - 1]
            seed = base_seed + (r * 100) + w
            tau_start = random.uniform(1.4, 1.6)
            init_temp = random.uniform(3000.0, 5000.0)
            
            job = pool.apply_async(
                worker_process,
                args=(w, r, ds, global_q_path, alpha, tau_start, init_temp, seed, iterations, output_dir)
            )
            jobs.append(job)
            
        pool.close()
        pool.join()
        
        # Collect and evaluate results
        round_metrics = [job.get() for job in jobs]
        
        total_visits = np.zeros((27, 8))
        weighted_q_sum = np.zeros((27, 8))
        
        accepted_workers = 0
        for metrics in round_metrics:
            entropy = metrics["entropy"]
            max_freq = metrics["max_freq"]
            
            # Policy collapse check: low entropy or >90% single action spam
            if max_freq > 0.90 or entropy < 0.5:
                print(f"  [REJECT] W{metrics['worker_id']:02d} | collapsed! (max_freq: {max_freq:.2f}, entropy: {entropy:.2f})")
                continue
                
            print(f"  [ACCEPT] W{metrics['worker_id']:02d} | max_freq: {max_freq:.2f}, entropy: {entropy:.2f}, best_cost: {metrics['best_cost']:.2f}")
            accepted_workers += 1
            
            w_sel = QLearningOperatorSelector()
            w_sel.load(metrics["q_out_path"])
            
            total_visits += w_sel.visits
            weighted_q_sum += w_sel.Q * w_sel.visits
            
        # Merge Logic
        if accepted_workers == 0:
            print("  [WARNING] All workers collapsed! Keeping previous global Q.")
        else:
            new_global_Q = np.zeros((27, 8))
            if os.path.exists(global_q_path):
                prev_sel = QLearningOperatorSelector()
                prev_sel.load(global_q_path)
                new_global_Q = prev_sel.Q.copy()
            
            # Weighted merge strictly where combined visits >= 5
            mask = total_visits >= 5
            new_global_Q[mask] = weighted_q_sum[mask] / total_visits[mask]
            
            # Clip Q values to avoid lucky inflation
            new_global_Q = np.clip(new_global_Q, -5.0, 5.0)
            
            master_selector = QLearningOperatorSelector()
            master_selector.Q = new_global_Q
            master_selector.save(global_q_path)
            
        print(f"  >> Merged {accepted_workers} valid workers into Global Q.")

    print(f"\n[DONE] Multi-round training complete. Final Q-table saved to: {global_q_path}")

if __name__ == "__main__":
    main()
