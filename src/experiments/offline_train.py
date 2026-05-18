import sys
import os
import json
import random
import numpy as np

sys.path.append(os.getcwd())

from src.algorithms.rl.tabular_base import QLearningOperatorSelector
from src.algorithms.rl.tabular_base import RLBaseALNS
from src.utils.data_loader import MarineDataset

class PrioritizedReplayBuffer:
    def __init__(self, data):
        self.data = data
        self.priorities = np.ones(len(data), dtype=float)
        
        # Calculate initial priorities based on the rules
        print("Calculating initial priorities...")
        for i, transition in enumerate(self.data):
            # Base priority could be small before first pass, but let's use the shaping rules
            priority = 0.1 # Base minimum
            
            # Boost 1: improved_best
            if transition.get("improved_best", False):
                priority *= 2.0
                
            # Boost 2: deep stagnation + rigid (state 6)
            if transition.get("old_state", transition.get("state", -1)) == 6:
                priority *= 1.5
                
            self.priorities[i] = priority

    def sample(self, batch_size):
        probs = self.priorities / np.sum(self.priorities)
        indices = np.random.choice(len(self.data), batch_size, p=probs, replace=True)
        samples = [self.data[idx] for idx in indices]
        return indices, samples

    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            # Base priority = abs(td_error)
            priority = abs(td_error) + 1e-6
            
            transition = self.data[idx]
            
            # Re-apply boosts
            if transition.get("improved_best", False):
                priority *= 2.0
            if transition.get("old_state", transition.get("state", -1)) == 6:
                priority *= 1.5
                
            self.priorities[idx] = priority


def fast_validate(selector, ds_name="marine_debris_50_clustered_outliers_03.csv"):
    try:
        dataset = MarineDataset(ds_name)
    except Exception:
        return float('inf')
        
    alns = RLBaseALNS(dataset=dataset, selector=selector)
    # Freeze learning, small tau
    selector.set_tau(0.01)
    
    # Very fast validation run
    results = alns.solve(iterations=500, learn=False)
    return results["final_cost"]


def offline_train(round_num):
    buffer_path = f"data/buffers/dagger_round_{round_num}.json"
    if not os.path.exists(buffer_path):
        print(f"Buffer {buffer_path} not found!")
        return
        
    print(f"Loading buffer from {buffer_path}...")
    with open(buffer_path, "r") as f:
        data = json.load(f)
        
    print(f"Loaded {len(data)} transitions.")
    
    buffer = PrioritizedReplayBuffer(data)
    
    # Load base Q-table if round > 1
    selector = QLearningOperatorSelector(n_states=12, n_actions=20, alpha=0.05, gamma=0.92, tau_start=0.15)
    if round_num > 1:
        q_path = f"data/models/dagger_round_{round_num-1}_q.npz"
        if os.path.exists(q_path):
            selector.load(q_path)
            print(f"Loaded previous Q-table from {q_path}")
            
    epochs = 50
    iters_per_epoch = 12000
    batch_size = 64
    
    best_val = float('inf')
    patience = 7
    epochs_without_improvement = 0
    
    os.makedirs("data/models", exist_ok=True)
    out_path = f"data/models/dagger_round_{round_num}_q.npz"
    
    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ---")
        
        total_td_error = 0
        
        for _ in range(iters_per_epoch // batch_size):
            indices, batch = buffer.sample(batch_size)
            td_errors = []
            
            for transition in batch:
                state = transition.get("old_state", transition.get("state"))
                action = transition["action_id"]
                reward = transition["reward"]
                next_state = transition["new_state"]
                
                # Perform Q-update
                td_error = selector.update(state, action, reward, next_state)
                td_errors.append(td_error)
                total_td_error += abs(td_error)
                
            buffer.update_priorities(indices, td_errors)
            
        avg_td = total_td_error / iters_per_epoch
        print(f"  Avg TD Error: {avg_td:.4f}")
        
        # Validation
        val_score = fast_validate(selector)
        print(f"  Validation Score (500 iters): {val_score:.2f}")
        
        if val_score < best_val:
            best_val = val_score
            epochs_without_improvement = 0
            selector.save(out_path)
            print(f"  [+] New best! Saved to {out_path}")
        else:
            epochs_without_improvement += 1
            print(f"  [-] No improvement. Patience: {epochs_without_improvement}/{patience}")
            
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}!")
            break
            
    print(f"\nOffline training complete. Best model saved to {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    
    offline_train(args.round)
