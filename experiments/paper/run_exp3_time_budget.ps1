param(
    [ValidateSet("ALNS", "ALNS-Ada", "ALNS-Q")]
    [string]$Algorithm = "ALNS-Q",
    [int]$Runs = 10,
    [int]$SecondsPerDebris = 10,
    [int]$MaxIterations = 100000000,
    [int]$BaseSeed = 20450806,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo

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
$env:MAIN_ALNS_ITERATIONS = "$MaxIterations"
$env:MAIN_ALNS_ADA_ITERATIONS = "$MaxIterations"
$env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS = "$SecondsPerDebris"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = ($Datasets -join ",")

# Tuned ALNS-Q setting selected in Experiment 1.
$env:MAIN_ALNS_Q_ALPHA = "0.10"
$env:MAIN_ALNS_Q_GAMMA = "0.40"
$env:MAIN_ALNS_Q_TAU = "1.20"
$env:MAIN_ALNS_Q_TAU_MIN = "0.50"
$env:MAIN_ALNS_Q_TAU_DECAY = "0.9995"
$env:MAIN_ALNS_Q_STAGNATION_BINS = "600,3000"
$env:MAIN_ALNS_Q_NEIGHBOR_ENABLE_RATIO = "0.30"
$env:MAIN_ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB = "0.08"

Write-Host "=== Experiment 3 time budget: algorithm=$Algorithm datasets=$($Datasets.Count) ==="
Write-Host "budget=$SecondsPerDebris * N seconds | max_iterations=$MaxIterations | runs=$Runs"
if ($DryRun) {
    Write-Host "Dry-run only: main.py was not started."
    exit 0
}
python -u main.py



