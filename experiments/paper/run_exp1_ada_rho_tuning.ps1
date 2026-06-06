param(
    [int]$Runs = 20,
    [int]$Iterations = 20000,
    [int]$BaseSeed = 20450806,
    [int]$Workers = 4,
    [string]$RunName = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
. "$PSScriptRoot\clear_selected_param_overrides.ps1"

$env:MAIN_DATA_FILE = "benchmark_marine_debris/datasets"
$env:MAIN_DISTANCE_MATRIX_FILE = "benchmark_marine_debris/distance"
$env:MAIN_ALGORITHMS = "ALNS-Ada"
$env:MAIN_NUM_RUNS = "$Runs"
$env:MAIN_ITERATIONS = "$Iterations"
$env:MAIN_ALNS_ADA_ITERATIONS = "$Iterations"
$env:MAIN_WRITE_HISTORY = "true"
$env:MAIN_WRITE_OPERATOR_STATS = "true"
$env:MAIN_PROGRESS_LOG_EVERY = "$Iterations"
$env:MAIN_WORKERS = "$Workers"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_RUN_DIR -ErrorAction SilentlyContinue
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = "val/100_heterogeneous/marine_debris_100_heterogeneous_03.csv"

$Values = @("0.05", "0.10", "0.20", "0.30", "0.50")

Write-Host "Experiment 1-B: ALNS-Ada rho tuning"
Write-Host "  values: $($Values.Count) | datasets: 1 | runs/value: $Runs | iterations: $Iterations | workers: $Workers"

foreach ($Rho in $Values) {
    $Tag = "rho_" + $Rho.Replace(".", "")
    if ($DryRun) {
        Write-Host "DRY-RUN ${Tag}: rho=$Rho"
        continue
    }

    $env:MAIN_RESULTS_ROOT = "results/paper_experiments/exp1_ada_rho_tuning/$Tag"
    if ($RunName.Trim()) {
        $env:MAIN_RUN_DIR = "results/paper_experiments/exp1_ada_rho_tuning/$Tag/$RunName"
    }
    else {
        Remove-Item Env:MAIN_RUN_DIR -ErrorAction SilentlyContinue
    }
    $env:MAIN_ALNS_ADA_RHO = $Rho

    Write-Host "=== Exp1-B Ada: $Tag ==="
    python -u main.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
