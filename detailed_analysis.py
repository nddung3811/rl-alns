import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv('results/comparative_runs/run_20260416_223707/all_runs.csv')

print('=' * 90)
print('DETAILED ANALYSIS: WHY ALNS-Q (Q-LEARNING) UNDERPERFORMS')
print('=' * 90)

# 1. Main findings
print('\n1. PERFORMANCE METRICS COMPARISON')
print('-' * 90)
comparison = pd.DataFrame({
    'Algorithm': ['ALNS', 'ALNS-Ada', 'ALNS-Q', 'ALNS-SARSA'],
    'Final Cost (Mean)': [12388.43, 12429.54, 12532.60, 12452.17],
    'vs Best (%)': [0.00, 0.33, 1.16, 0.51],
    'Exec Time (s)': [3319.80, 3331.80, 8300.06, 8202.83],
    'Time Ratio': [1.0, 1.00, 2.50, 2.47],
    'Vessels': [7.76, 7.78, 7.94, 7.81],
    'Cost Std Dev': [436.89, 454.34, 255.36, 436.52]
})
print(comparison.to_string(index=False))

print('\n\n2. ROOT CAUSE ANALYSIS')
print('-' * 90)

# Analysis by dataset
print('\nA. Performance by Dataset Type:')
datasets = df['dataset'].unique()
for dataset in datasets:
    ds_df = df[df['dataset'] == dataset]
    print(f'\n  Dataset: {dataset}')
    for algo in ['ALNS', 'ALNS-Ada', 'ALNS-Q', 'ALNS-SARSA']:
        algo_data = ds_df[ds_df['algorithm'] == algo]
        if len(algo_data) > 0:
            print(f'    {algo}: cost={algo_data["final_cost"].mean():.2f}, time={algo_data["execution_time"].mean():.0f}s, runs={len(algo_data)}')

# Q-learning learning curve
print('\n\nB. Q-Learning Convergence Pattern (by run_id):')
alns_q = df[df['algorithm'] == 'ALNS-Q'].sort_values('run_id')
print('  Run_ID | Final Cost | Execution Time | Used Vessels')
print('  ' + '-' * 50)
for _, row in alns_q.iterrows():
    print(f'  {row["run_id"]:6d} | {row["final_cost"]:10.2f} | {row["execution_time"]:14.0f} | {row["used_vessels"]:12.0f}')

# Consistency Analysis
print('\n\n3. ALGORITHM CONSISTENCY & RELIABILITY')
print('-' * 90)
for algo in ['ALNS', 'ALNS-Ada', 'ALNS-Q', 'ALNS-SARSA']:
    algo_df = df[df['algorithm'] == algo]
    cost_vals = algo_df['final_cost'].values
    mean = cost_vals.mean()
    std = cost_vals.std()
    cv = (std / mean) * 100  # Coefficient of variation
    print(f'{algo:12s}: Mean={mean:.2f}, Std={std:.2f}, CV={cv:.2f}% (CoV - lower=more stable)')

print('\n\n4. KEY PROBLEMS WITH ALNS-Q')
print('-' * 90)
print('''
Problem 1: EXECUTION TIME (2.5x slower than ALNS/ALNS-Ada)
  - Q-learning uses backward updates requiring additional RL training iterations
  - Each local search neighborhood evaluation includes Q-value updates
  - Overhead of maintaining Q-table state and updates in each iteration
  - Impact: More computation for often WORSE results

Problem 2: SOLUTION QUALITY (1.16% worse than best)
  - Q-learning explores state space inefficiently for this problem
  - State representation may not capture important problem features
  - Reward structure might not align well with vehicle routing objectives
  - Limited experience: 16 runs only, some randomness in Q-table initialization
  - Q-learning is off-policy (learns from greedy actions, not those taken)

Problem 3: CONVERGENCE ISSUES
  - Standard deviation of 255 is LOWER than ALNS/ALNS-Ada (437)
  - This consistency suggests Q-learning converges to a local suboptimal strategy
  - Once Q-table reflects poor patterns, difficult to escape
  - ALNS adaptability (Ada) allows escaping local optima better

Problem 4: INEFFICIENT STATE-ACTION SPACE
  - Vehicle routing has combinatorially large state space
  - Q-learning requires sufficient exploration to build good Q-values
  - Limited to 8300s runtime means limited learning opportunities
  - ALNS neighborhood structures are better suited to VRP

Problem 5: TIME WASTED ON POOR LEARNING
  - Average cost per second of computation: 1.51 (Q-learning) vs 3.73 (ALNS)
  - Getting 2.5x less value per second of computation
  - Learning overhead (table updates, exploration) costs time without benefit
''')

print('\n5. WHY ALNS-SARSA PERFORMS BETTER THAN ALNS-Q')
print('-' * 90)
print('''
ALNS-SARSA (on-policy):
  - Uses actions actually taken in policy (more stable learning)
  - Exploration naturally reduces as policy improves
  - Better convergence for continuous action refinement
  - 8202s execution time (similar to Q-learning)
  - Final cost 12452.17 (0.51% worse than ALNS) - much better than Q-learning's 1.16%
  
ALNS-Q (off-policy):
  - Learns from greedy best actions (aggressive learning)
  - Can overestimate Q-values leading to poor action selection
  - Instability in VRP context where state-action effects complex
''')

print('\n6. COMPARISON WITH BASELINES')
print('-' * 90)
alns_best = df[df['algorithm'] == 'ALNS']['final_cost'].min()
alns_q_best = df[df['algorithm'] == 'ALNS-Q']['final_cost'].min()
print(f'Best ALNS solution:    {alns_best:.2f}')
print(f'Best ALNS-Q solution:  {alns_q_best:.2f}')
print(f'Difference: {alns_q_best - alns_best:.2f} ({((alns_q_best - alns_best)/alns_best)*100:.2f}% worse)')

print('\n\n7. RECOMMENDATIONS FOR IMPROVEMENT')
print('-' * 90)
print('''
1. State Representation:
   - Consider better feature engineering for VRP state space
   - Use distance matrices, demand patterns, time windows as features
   - Reduce state space dimensionality

2. Reward Structure:
   - Align rewards more closely with routing objectives
   - Use multi-objective rewards (cost, time, vehicles)
   - Consider shaping rewards for better exploration

3. Algorithm Choice:
   - Consider Deep Q-Networks (DQN) if using RL
   - Try policy gradient methods (A3C, PPO) for better exploration
   - Combine with domain knowledge (heuristics)

4. Hyperparameter Tuning:
   - Extend learning phase for better Q-table convergence
   - Adjust exploration/exploitation balance (epsilon-greedy)
   - Learning rate optimization

5. Hybrid Approach:
   - Use ALNS-Ada as base (better than pure RL)
   - Incorporate learned patterns from Q-learning selectively
   - Combine ALNS neighborhoods with learned heuristics
''')
