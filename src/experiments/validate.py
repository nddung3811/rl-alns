import sys
import os
import time

sys.path.append(os.getcwd())

from src.algorithms.rl_base import QLearningOperatorSelector, RLBaseALNS
from src.utils.data_loader import MarineDataset

def run_validation(q_model_path):
    dataset_name = "marine_debris_50_clustered_outliers_03.csv"
    runs = 10
    iterations = 10000
    
    print(f"--- VALIDATION SCRIPT ---")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {q_model_path}")
    print(f"Runs: {runs}, Iterations: {iterations}")
    
    try:
        dataset = MarineDataset(dataset_name)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
        
    selector = QLearningOperatorSelector(n_states=9, n_actions=20)
    if os.path.exists(q_model_path):
        selector.load(q_model_path)
        print("Loaded Q-table successfully.")
    else:
        print("WARNING: Q-table not found. Using uninitialized policy.")
        
    # Freeze learning, small exploration tau
    selector.set_tau(0.01)
    
    scores = []
    
    for r in range(runs):
        print(f"\nRun {r+1}/{runs}...")
        t0 = time.time()
        
        # Fresh ALNS instance
        alns = RLBaseALNS(dataset=dataset, selector=selector)
        results = alns.solve(iterations=iterations, learn=False)
        
        final_cost = results['final_cost']
        exec_time = time.time() - t0
        
        scores.append(final_cost)
        print(f"  Final Cost: {final_cost:.2f} (Time: {exec_time:.2f}s)")
        
    mean_score = sum(scores) / len(scores)
    best_score = min(scores)
    
    print(f"\n--- Validation Results ---")
    print(f"Mean Cost: {mean_score:.2f}")
    print(f"Best Cost: {best_score:.2f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to Q-table .npz file")
    args = parser.parse_args()
    
    run_validation(args.model)
