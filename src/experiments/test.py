import sys
import os
import time
import numpy as np

sys.path.append(os.getcwd())

from src.algorithms.rl_base import QLearningOperatorSelector, RLBaseALNS
from src.utils.data_loader import MarineDataset

def run_test(q_model_path):
    datasets = ["marine_debris_50_clustered_outliers_01.csv", "marine_debris_50_clustered_outliers_02.csv"]
    runs = 15
    iterations = 15000
    
    print(f"--- FINAL TEST SCRIPT ---")
    print(f"Model: {q_model_path}")
    print(f"Runs per dataset: {runs}, Iterations: {iterations}")
    
    selector = QLearningOperatorSelector(n_states=9, n_actions=20)
    if os.path.exists(q_model_path):
        selector.load(q_model_path)
        print("Loaded Q-table successfully.")
    else:
        print("WARNING: Q-table not found. Using uninitialized policy.")
        
    # Freeze learning, small exploration tau
    selector.set_tau(0.01)
    
    all_results = {}
    
    for ds_name in datasets:
        print(f"\n--- Testing on {ds_name} ---")
        try:
            dataset = MarineDataset(ds_name)
        except Exception as e:
            print(f"Error loading {ds_name}: {e}")
            continue
            
        scores = []
        for r in range(runs):
            t0 = time.time()
            alns = RLBaseALNS(dataset=dataset, selector=selector)
            
            # Learn = False enforces frozen policy
            results = alns.solve(iterations=iterations, learn=False)
            
            final_cost = results['final_cost']
            exec_time = time.time() - t0
            
            scores.append(final_cost)
            print(f"  Run {r+1}/{runs} | Final Cost: {final_cost:.2f} (Time: {exec_time:.2f}s)")
            
        mean_score = sum(scores) / len(scores)
        best_score = min(scores)
        
        all_results[ds_name] = {
            "mean": mean_score,
            "best": best_score,
            "scores": scores
        }
        
    print(f"\n======================================")
    print(f"--- Final Aggregate Test Results ---")
    for ds_name, res in all_results.items():
        print(f"{ds_name}: Mean = {res['mean']:.2f}, Best = {res['best']:.2f}")
    print(f"======================================")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to Q-table .npz file")
    args = parser.parse_args()
    
    run_test(args.model)
