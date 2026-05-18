import sys
import os
import random
import time
import json
import numpy as np

sys.path.append(os.getcwd())

from src.utils.data_loader import MarineDataset
from src.algorithms.rl.tabular_base import RLBaseALNS, QLearningOperatorSelector
from src.algorithms.rl.operator_utils import curated_actions


class MixedPolicySelector(QLearningOperatorSelector):
    def __init__(self, base_selector, mix_ratios):
        # mix_ratios is a dict like {"q": 0.5, "adaptive": 0.3, "random": 0.2}
        self.__dict__.update(base_selector.__dict__)
        self.mix_ratios = mix_ratios
        
        # Simple adaptive weights (mocked for collection)
        self.adaptive_weights = np.ones(self.n_actions)

    def select_action(self, state, explore_p=0.0):
        # Determine policy for this step
        rand_val = random.random()
        cumulative = 0.0
        selected_policy = "random"
        
        for policy, ratio in self.mix_ratios.items():
            cumulative += ratio
            if rand_val <= cumulative:
                selected_policy = policy
                break

        if selected_policy == "q":
            q_vals = self.Q[state]
            max_q = np.max(q_vals)
            exp_q = np.exp((q_vals - max_q) / max(1e-6, self.tau))
            probs = exp_q / np.sum(exp_q)
            action_id = int(np.random.choice(self.n_actions, p=probs))
            mode = "learned_q"
            
        elif selected_policy == "adaptive":
            probs = self.adaptive_weights / np.sum(self.adaptive_weights)
            action_id = int(np.random.choice(self.n_actions, p=probs))
            mode = "adaptive"
            
        else: # random
            action_id = random.randrange(self.n_actions)
            mode = "random"

        return {
            "action_id": action_id,
            "mode": mode,
            "q_value": float(self.Q[state, action_id]),
            "tau": self.tau,
        }

    def update(self, state, action_id, reward, next_state):
        # Update adaptive weights simple heuristic
        self.adaptive_weights[action_id] = 0.95 * self.adaptive_weights[action_id] + 0.05 * max(0, reward)
        # Call base update
        return super().update(state, action_id, reward, next_state)


def collect_data(round_num, mix_ratios):
    datasets = [f"marine_debris_50_clustered_outliers_{i:02d}.csv" for i in range(4, 11)]
    runs_per_instance = 5
    iterations = 5000
    
    buffer = []
    
    # Load base Q-table if round > 1
    base_selector = QLearningOperatorSelector(n_states=12, n_actions=len(curated_actions()))
    if round_num > 1:
        q_path = f"data/models/dagger_round_{round_num-1}_q.npz"
        if os.path.exists(q_path):
            base_selector.load(q_path)
            print(f"Loaded Q-table from {q_path}")
        else:
            print(f"Warning: {q_path} not found. Using uninitialized Q-table.")
            
    for ds_name in datasets:
        print(f"\n--- Collecting on {ds_name} ---")
        try:
            dataset = MarineDataset(ds_name)
        except Exception as e:
            print(f"Error loading {ds_name}: {e}")
            continue
            
        for run in range(runs_per_instance):
            print(f"  Run {run+1}/{runs_per_instance}...")
            
            # Create a fresh mixed selector for each run
            selector = MixedPolicySelector(base_selector, mix_ratios)
            alns = RLBaseALNS(dataset=dataset, selector=selector)
            
            # Solve and collect
            results = alns.solve(iterations=iterations, learn=False) # We don't train online here, we just collect
            
            # Add transitions to buffer
            buffer.extend(results['cost_history'])
            
    # Save buffer
    os.makedirs("data/buffers", exist_ok=True)
    buffer_path = f"data/buffers/dagger_round_{round_num}.json"

    def _json_default(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    with open(buffer_path, "w") as f:
        json.dump(buffer, f, default=_json_default)
        
    print(f"\nCollection complete. Saved {len(buffer)} transitions to {buffer_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--q_ratio", type=float, default=0.0)
    parser.add_argument("--adaptive_ratio", type=float, default=0.5)
    parser.add_argument("--random_ratio", type=float, default=0.5)
    args = parser.parse_args()
    
    mix = {
        "q": args.q_ratio,
        "adaptive": args.adaptive_ratio,
        "random": args.random_ratio
    }
    
    collect_data(args.round, mix)
