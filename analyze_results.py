import pandas as pd
import numpy as np

# Load the data
df = pd.read_csv('results/comparative_runs/run_20260416_223707/all_runs.csv')

# Get summary statistics by algorithm
summary = df.groupby('algorithm').agg({
    'final_cost': ['mean', 'std', 'min', 'max'],
    'execution_time': ['mean', 'std', 'min', 'max'],
    'used_vessels': ['mean', 'std', 'min', 'max'],
    'avg_capacity_util_pct': 'mean',
    'max_route_time_h': 'mean'
}).round(2)

print('=' * 80)
print('SUMMARY STATISTICS BY ALGORITHM')
print('=' * 80)
print(summary)
print()

# Get algorithm counts
print('Number of runs per algorithm:')
print(df['algorithm'].value_counts().sort_index())
print()

# Focus on Q-learning vs others
print('=' * 80)
print('DETAILED COMPARISON: ALNS-Q vs OTHER ALGORITHMS')
print('=' * 80)

for algo in ['ALNS', 'ALNS-Ada', 'ALNS-Q', 'ALNS-SARSA']:
    algo_df = df[df['algorithm'] == algo]
    print(f'\n{algo}:')
    print(f'  Runs: {len(algo_df)}')
    print(f'  Final Cost: mean={algo_df["final_cost"].mean():.2f}, median={algo_df["final_cost"].median():.2f}, std={algo_df["final_cost"].std():.2f}')
    print(f'  Execution Time (s): mean={algo_df["execution_time"].mean():.2f}, median={algo_df["execution_time"].median():.2f}')
    print(f'  Used Vessels: mean={algo_df["used_vessels"].mean():.2f}, median={algo_df["used_vessels"].median():.2f}')
    print(f'  Best Cost: {algo_df["final_cost"].min():.2f}')
    print(f'  Worst Cost: {algo_df["final_cost"].max():.2f}')

# Performance ranking
print('\n' + '=' * 80)
print('RANKING BY FINAL COST (Mean)')
print('=' * 80)
algo_means = df.groupby('algorithm')['final_cost'].mean().sort_values()
for i, (algo, cost) in enumerate(algo_means.items(), 1):
    print(f'{i}. {algo}: {cost:.2f}')

# Relative performance vs best
best_cost = algo_means.min()
print('\n' + '=' * 80)
print('PERFORMANCE VS BEST (ALNS):')
print('=' * 80)
for algo in ['ALNS', 'ALNS-Ada', 'ALNS-Q', 'ALNS-SARSA']:
    mean_cost = df[df['algorithm'] == algo]['final_cost'].mean()
    diff = mean_cost - best_cost
    pct_diff = (diff / best_cost) * 100
    print(f'{algo}: +{diff:.2f} ({pct_diff:.2f}% worse than best)')

# Execution time comparison
print('\n' + '=' * 80)
print('EXECUTION TIME (seconds) - Time vs Quality Trade-off')
print('=' * 80)
for algo in ['ALNS', 'ALNS-Ada', 'ALNS-Q', 'ALNS-SARSA']:
    time_mean = df[df['algorithm'] == algo]['execution_time'].mean()
    cost_mean = df[df['algorithm'] == algo]['final_cost'].mean()
    ratio = cost_mean / time_mean  # Cost per second (lower is better in terms of efficiency)
    print(f'{algo}: {time_mean:.0f}s, Cost: {cost_mean:.2f}, Cost/Time: {ratio:.4f}')
