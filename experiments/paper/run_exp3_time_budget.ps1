param(
    [ValidateSet("ALNS", "ALNS-Ada", "ALNS-Q")]
    [string]$Algorithm = "ALNS-Q",
    [int]$Runs = 10,
    [int]$SecondsPerDebris = 5,
    [int]$MaxIterations = 100000000,
    [int]$BaseSeed = 20450806,
    [int]$Workers = 4,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
. "$PSScriptRoot\clear_selected_param_overrides.ps1"

$Slug = $Algorithm.ToLower().Replace("-", "_").Replace(" ", "_")
$Sizes = @(10, 20, 30, 50, 100, 200)
$Families = @("normal", "heterogeneous", "clustered_outliers")
$Datasets = @()
foreach ($Size in $Sizes) {
    foreach ($Family in $Families) {
        foreach ($Instance in @(1, 2)) {
            $Id = "{0:D2}" -f $Instance
            $Datasets += "test/$($Size)_$Family/marine_debris_$($Size)_$($Family)_$Id.csv"
        }
    }
}

$env:MAIN_DATA_FILE = "benchmark_marine_debris/datasets"
$env:MAIN_DISTANCE_MATRIX_FILE = "benchmark_marine_debris/distance"
$env:MAIN_RESULTS_ROOT = "results/paper_experiments/exp3_time_budget/sequential/$Slug"
$env:MAIN_ALGORITHMS = $Algorithm
$env:MAIN_NUM_RUNS = "$Runs"
$env:MAIN_ITERATIONS = "$MaxIterations"
$env:MAIN_WORKERS = "$Workers"
$env:MAIN_ALNS_ITERATIONS = "$MaxIterations"
$env:MAIN_ALNS_ADA_ITERATIONS = "$MaxIterations"
$env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS = "$SecondsPerDebris"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
$env:MAIN_WRITE_HISTORY = "true"
$env:MAIN_WRITE_OPERATOR_STATS = "true"
$env:MAIN_PROGRESS_LOG_EVERY = "$MaxIterations"
$env:MAIN_PRINT_ALNS_Q_CONFIG = "false"
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = ($Datasets -join ",")

Write-Host "=== Experiment 3 time budget: algorithm=$Algorithm datasets=$($Datasets.Count) workers=$Workers ==="
Write-Host "budget=$SecondsPerDebris * N seconds | max_iterations=$MaxIterations | runs=$Runs"
if ($DryRun) {
    Write-Host "Dry-run only: main.py was not started."
    exit 0
}
python -u main.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
