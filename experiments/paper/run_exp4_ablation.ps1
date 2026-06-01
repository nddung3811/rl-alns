param(
    [ValidateSet("full", "no_q", "no_bridge", "no_neighbor", "no_compact_state", "no_pressure_state")]
    [string]$Variant = "full",
    [int]$Iterations = 20000,
    [int]$Runs = 5,
    [int]$BaseSeed = 20450806,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo

$Datasets = @(
    "train/100_normal/marine_debris_100_normal_05.csv",
    "train/100_heterogeneous/marine_debris_100_heterogeneous_05.csv",
    "train/100_clustered_outliers/marine_debris_100_clustered_outliers_05.csv"
)

$env:MAIN_DATA_FILE = "benchmark_marine_debris/datasets"
$env:MAIN_DISTANCE_MATRIX_FILE = "benchmark_marine_debris/distance"
$env:MAIN_RESULTS_ROOT = "results/paper_experiments/exp4_ablation/$Variant"
$env:MAIN_ALGORITHMS = "ALNS-Q"
$env:MAIN_NUM_RUNS = "$Runs"
$env:MAIN_ITERATIONS = "$Iterations"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS -ErrorAction SilentlyContinue
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = ($Datasets -join ",")

# Tuned configuration selected from Experiment 1.
$env:MAIN_ALNS_Q_ALPHA = "0.10"
$env:MAIN_ALNS_Q_GAMMA = "0.40"
$env:MAIN_ALNS_Q_TAU = "1.20"
$env:MAIN_ALNS_Q_TAU_MIN = "0.50"
$env:MAIN_ALNS_Q_TAU_DECAY = "0.9995"
$env:MAIN_ALNS_Q_STAGNATION_BINS = "600,3000"
$env:MAIN_ALNS_Q_NEIGHBOR_ENABLE_RATIO = "0.30"
$env:MAIN_ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB = "0.08"

# Explicit defaults prevent inherited terminal variables from contaminating
# the ablation comparison.
$env:MAIN_ALNS_Q_USE_Q_VALUES = "true"
$env:MAIN_ALNS_Q_USE_BRIDGE = "true"
$env:MAIN_ALNS_Q_USE_NEIGHBOR = "true"
$env:MAIN_ALNS_Q_USE_COMPACT_STATE = "true"
$env:MAIN_ALNS_Q_USE_PRESSURE_STATE = "true"

switch ($Variant) {
    "no_q" { $env:MAIN_ALNS_Q_USE_Q_VALUES = "false" }
    "no_bridge" { $env:MAIN_ALNS_Q_USE_BRIDGE = "false" }
    "no_neighbor" { $env:MAIN_ALNS_Q_USE_NEIGHBOR = "false" }
    "no_compact_state" { $env:MAIN_ALNS_Q_USE_COMPACT_STATE = "false" }
    "no_pressure_state" { $env:MAIN_ALNS_Q_USE_PRESSURE_STATE = "false" }
}

Write-Host "=== Experiment 4 ablation ==="
Write-Host "variant=$Variant runs=$Runs iterations=$Iterations"
Write-Host "datasets:"
$Datasets | ForEach-Object { Write-Host "  $_" }
Write-Host "switches:"
Write-Host "  use_q_values=$env:MAIN_ALNS_Q_USE_Q_VALUES"
Write-Host "  use_bridge=$env:MAIN_ALNS_Q_USE_BRIDGE"
Write-Host "  use_neighbor=$env:MAIN_ALNS_Q_USE_NEIGHBOR"
Write-Host "  use_compact_state=$env:MAIN_ALNS_Q_USE_COMPACT_STATE"
Write-Host "  use_pressure_state=$env:MAIN_ALNS_Q_USE_PRESSURE_STATE"

if ($DryRun) {
    Write-Host "Dry-run only: main.py was not started."
    exit 0
}

python -u main.py




