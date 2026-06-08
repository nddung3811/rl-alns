param(
    [ValidateSet("ALNS", "ALNS-Ada", "ALNS-Q")]
    [string]$Algorithm = "ALNS-Q",
    [int]$Iterations = 20000,
    [int]$Runs = 10,
    [int]$BaseSeed = 20450806,
    [int]$Workers = 4
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
. "$PSScriptRoot\clear_selected_param_overrides.ps1"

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
$env:MAIN_WORKERS = "$Workers"
$env:MAIN_WRITE_HISTORY = "true"
$env:MAIN_WRITE_OPERATOR_STATS = "true"
$env:MAIN_PROGRESS_LOG_EVERY = "$Iterations"
$env:MAIN_PRINT_ALNS_Q_CONFIG = "false"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS -ErrorAction SilentlyContinue
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = ($Datasets -join ",")

Write-Host "=== Experiment 3 quality: algorithm=$Algorithm datasets=$($Datasets.Count) workers=$Workers ==="
$Datasets | ForEach-Object { Write-Host "  $_" }
python -u main.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
