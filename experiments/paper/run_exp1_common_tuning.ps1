param(
    [int]$Runs = 5,
    [int]$Iterations = 20000,
    [int]$BaseSeed = 20450806,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
. "$PSScriptRoot\clear_selected_param_overrides.ps1"

$env:MAIN_DATA_FILE = "benchmark_marine_debris/datasets"
$env:MAIN_DISTANCE_MATRIX_FILE = "benchmark_marine_debris/distance"
$env:MAIN_ALGORITHMS = "ALNS"
$env:MAIN_NUM_RUNS = "$Runs"
$env:MAIN_ITERATIONS = "$Iterations"
$env:MAIN_ALNS_ITERATIONS = "$Iterations"
$env:MAIN_WRITE_HISTORY = "true"
$env:MAIN_WRITE_OPERATOR_STATS = "true"
$env:MAIN_PROGRESS_LOG_EVERY = "$Iterations"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS -ErrorAction SilentlyContinue
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = "val/100_normal/marine_debris_100_normal_03.csv,val/100_heterogeneous/marine_debris_100_heterogeneous_03.csv,val/100_clustered_outliers/marine_debris_100_clustered_outliers_03.csv"

$Selected = python scripts/print_selected_params.py | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Base = @{
    Temperature = $Selected.common.initial_temperature
    Cooling = $Selected.common.cooling_rate
    Restart = $Selected.common.restart_stagnation
    RestartFloor = $Selected.common.restart_temperature_floor
    Elite = $Selected.common.elite_size
    QMin = $Selected.common.destroy_q_min_abs
    QMax = $Selected.common.destroy_q_max_abs
}

function New-Cfg {
    param([string]$Tag, [hashtable]$Override = @{})
    $Cfg = @{}
    foreach ($Key in $Base.Keys) { $Cfg[$Key] = $Base[$Key] }
    foreach ($Key in $Override.Keys) { $Cfg[$Key] = $Override[$Key] }
    $Cfg["Tag"] = $Tag
    return $Cfg
}

# One-factor-at-a-time screening. The reference value of each group appears
# only once so the server does not repeat equivalent runs.
$Configs = @(
    (New-Cfg "reference"),
    (New-Cfg "temperature_1000" @{ Temperature = "1000" }),
    (New-Cfg "temperature_2500" @{ Temperature = "2500" }),
    (New-Cfg "temperature_6000" @{ Temperature = "6000" }),
    (New-Cfg "cooling_9990" @{ Cooling = "0.9990" }),
    (New-Cfg "cooling_9998" @{ Cooling = "0.9998" }),
    (New-Cfg "restart_400" @{ Restart = "400" }),
    (New-Cfg "restart_1000" @{ Restart = "1000" }),
    (New-Cfg "restart_1600" @{ Restart = "1600" }),
    (New-Cfg "elite_3" @{ Elite = "3" }),
    (New-Cfg "elite_8" @{ Elite = "8" }),
    (New-Cfg "destroy_3_6" @{ QMin = "3"; QMax = "6" }),
    (New-Cfg "destroy_7_12" @{ QMin = "7"; QMax = "12" })
)

Write-Host "Experiment 1-A: shared ALNS parameter tuning"
Write-Host "  policy: ALNS"
Write-Host "  configs: $($Configs.Count) | datasets: 3 | runs/value: $Runs | iterations: $Iterations"

foreach ($Cfg in $Configs) {
    if ($DryRun) {
        Write-Host "DRY-RUN $($Cfg.Tag): temp=$($Cfg.Temperature) cooling=$($Cfg.Cooling) restart=$($Cfg.Restart) floor=$($Cfg.RestartFloor) elite=$($Cfg.Elite) q=$($Cfg.QMin)-$($Cfg.QMax)"
        continue
    }

    $env:MAIN_RESULTS_ROOT = "results/paper_experiments/exp1_common_tuning/$($Cfg.Tag)"
    $env:MAIN_ALNS_COMMON_INITIAL_TEMPERATURE = $Cfg.Temperature
    $env:MAIN_ALNS_COMMON_COOLING_RATE = $Cfg.Cooling
    $env:MAIN_ALNS_COMMON_RESTART_STAGNATION = $Cfg.Restart
    $env:MAIN_ALNS_COMMON_RESTART_TEMPERATURE_FLOOR = $Cfg.RestartFloor
    $env:MAIN_ALNS_COMMON_ELITE_SIZE = $Cfg.Elite
    $env:MAIN_DESTROY_Q_MIN_ABS = $Cfg.QMin
    $env:MAIN_DESTROY_Q_MAX_ABS = $Cfg.QMax

    Write-Host "=== Exp1-A common: $($Cfg.Tag) ==="
    python -u main.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
