import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import MarineDataset
from src.algorithms.q_learning import ALNS_Q, QLearningOperatorSelector

def evaluate_merged_policy():
    global_q_path = "results/multi_round/global_Q_current.npz"
    if not os.path.exists(global_q_path):
        print(f"Error: Could not find merged Q-table at {global_q_path}")
        return
        
    # Unseen test datasets
    test_datasets = [
        "marine_debris_50_clustered_outliers_01.csv",
        "marine_debris_50_clustered_outliers_02.csv"
    ]
    
    print("="*60)
    print("  EVALUATING MERGED POLICY (ONLINE FINE-TUNING)")
    print("="*60)
    
    # Very small alpha for fine-tuning
    alpha_finetune = 0.01
    tau_test = 0.6  # keep exploration active but more greedy
    iterations = 15000
    
    for ds_name in test_datasets:
        print(f"\nEvaluating on {ds_name}...")
        
        # Initialize selector and load the prior merged knowledge
        selector = QLearningOperatorSelector()
        selector.load(global_q_path)
        
        # Override fine-tuning parameters
        selector.alpha = alpha_finetune
        selector.tau_start = tau_test
        selector.tau = tau_test
        
        try:
            dataset = MarineDataset(ds_name)
        except FileNotFoundError:
            print(f"  [ERROR] Dataset {ds_name} not found in data/ folder. Skipping.")
            continue
        
        # learn=True keeps the RL fine-tuning online on top of the prior Q
        solver = ALNS_Q(dataset=dataset, selector=selector)
        result = solver.solve(iterations=iterations, learn=True)
        
        best_cost = result["final_cost"]
        exec_time = result["execution_time"]
        
        print(f"  -> Best Cost: {best_cost:.2f} | Exec Time: {exec_time:.1f}s")
        
if __name__ == "__main__":
    evaluate_merged_policy()
