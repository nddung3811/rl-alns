param(
    [ValidateSet("ALNS", "ALNS-Ada", "ALNS-Q")]
    [string]$Algorithm = "ALNS-Q",
    [int]$Iterations = 20000,
    [int]$Runs = 10,
    [int]$BaseSeed = 20450806
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo

$Slug = $Algorithm.ToLower().Replace("-", "_").Replace(" ", "_")

$Datasets = @(
    "test/10_normal/marine_debris_10_normal_01.csv",
    "test/10_normal/marine_debris_10_normal_02.csv",
    "test/10_heterogeneous/marine_debris_10_heterogeneous_01.csv",
    "test/10_heterogeneous/marine_debris_10_heterogeneous_02.csv",
    "test/10_clustered_outliers/marine_debris_10_clustered_outliers_01.csv",
    "test/10_clustered_outliers/marine_debris_10_clustered_outliers_02.csv",
    "test/20_normal/marine_debris_20_normal_01.csv",
    "test/20_normal/marine_debris_20_normal_02.csv",
    "test/20_heterogeneous/marine_debris_20_heterogeneous_01.csv",
    "test/20_heterogeneous/marine_debris_20_heterogeneous_02.csv",
    "test/20_clustered_outliers/marine_debris_20_clustered_outliers_01.csv",
    "test/20_clustered_outliers/marine_debris_20_clustered_outliers_02.csv",
    "test/30_normal/marine_debris_30_normal_01.csv",
    "test/30_normal/marine_debris_30_normal_02.csv",
    "test/30_heterogeneous/marine_debris_30_heterogeneous_01.csv",
    "test/30_heterogeneous/marine_debris_30_heterogeneous_02.csv",
    "test/30_clustered_outliers/marine_debris_30_clustered_outliers_01.csv",
    "test/30_clustered_outliers/marine_debris_30_clustered_outliers_02.csv",
    "test/50_normal/marine_debris_50_normal_01.csv",
    "test/50_normal/marine_debris_50_normal_02.csv",
    "test/50_heterogeneous/marine_debris_50_heterogeneous_01.csv",
    "test/50_heterogeneous/marine_debris_50_heterogeneous_02.csv",
    "test/50_clustered_outliers/marine_debris_50_clustered_outliers_01.csv",
    "test/50_clustered_outliers/marine_debris_50_clustered_outliers_02.csv",
    "test/100_normal/marine_debris_100_normal_01.csv",
    "test/100_normal/marine_debris_100_normal_02.csv",
    "test/100_heterogeneous/marine_debris_100_heterogeneous_01.csv",
    "test/100_heterogeneous/marine_debris_100_heterogeneous_02.csv",
    "test/100_clustered_outliers/marine_debris_100_clustered_outliers_01.csv",
    "test/100_clustered_outliers/marine_debris_100_clustered_outliers_02.csv",
    "test/200_normal/marine_debris_200_normal_01.csv",
    "test/200_normal/marine_debris_200_normal_02.csv",
    "test/200_heterogeneous/marine_debris_200_heterogeneous_01.csv",
    "test/200_heterogeneous/marine_debris_200_heterogeneous_02.csv",
    "test/200_clustered_outliers/marine_debris_200_clustered_outliers_01.csv",
    "test/200_clustered_outliers/marine_debris_200_clustered_outliers_02.csv"
)

$env:MAIN_DATA_FILE = "benchmark_marine_debris/datasets"
$env:MAIN_DISTANCE_MATRIX_FILE = "benchmark_marine_debris/distance"
$env:MAIN_RESULTS_ROOT = "results/paper_experiments/exp3_quality/sequential/$Slug"
$env:MAIN_ALGORITHMS = $Algorithm
$env:MAIN_NUM_RUNS = "$Runs"
$env:MAIN_ITERATIONS = "$Iterations"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS -ErrorAction SilentlyContinue
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = ($Datasets -join ",")

# Tuned Q-learning-assisted ALNS configuration selected from Experiment 1.
$env:MAIN_ALNS_Q_ALPHA = "0.10"
$env:MAIN_ALNS_Q_GAMMA = "0.40"
$env:MAIN_ALNS_Q_TAU = "1.20"
$env:MAIN_ALNS_Q_TAU_MIN = "0.50"
$env:MAIN_ALNS_Q_TAU_DECAY = "0.9995"
$env:MAIN_ALNS_Q_STAGNATION_BINS = "600,3000"
$env:MAIN_ALNS_Q_NEIGHBOR_ENABLE_RATIO = "0.30"
$env:MAIN_ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB = "0.08"

Write-Host "=== Experiment 3 quality: algorithm=$Algorithm datasets=$($Datasets.Count) ==="
$Datasets | ForEach-Object { Write-Host "  $_" }
python -u main.py



