param(
    [int]$Iterations = 20000,
    [int]$Runs = 10,
    [int]$BaseSeed = 20450830,
    [string]$Datasets = "train/100_heterogeneous/marine_debris_100_heterogeneous_04.csv",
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
$env:MAIN_ALGORITHMS = "ALNS-Q"
$env:MAIN_NUM_RUNS = "$Runs"
$env:MAIN_ITERATIONS = "$Iterations"
$env:MAIN_ALNS_Q_ITERATIONS = "$Iterations"
$env:MAIN_WRITE_HISTORY = "true"
$env:MAIN_WRITE_OPERATOR_STATS = "true"
$env:MAIN_PROGRESS_LOG_EVERY = "$Iterations"
$env:MAIN_WORKERS = "$Workers"
$env:MAIN_PRINT_ALNS_Q_CONFIG = "false"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_RUN_DIR -ErrorAction SilentlyContinue
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = $Datasets

$Selected = python scripts/print_selected_params.py | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Base = @{
    Alpha = $Selected.alns_q.alpha
    Gamma = $Selected.alns_q.gamma
    Tau = $Selected.alns_q.tau
    TauMin = $Selected.alns_q.tau_min
    TauDecay = $Selected.alns_q.tau_decay
    Stag = $Selected.alns_q.stagnation_bins
    NeighborRatio = $Selected.alns_q.neighbor_enable_ratio
    NeighborProbe = $Selected.alns_q.neighbor_early_probe_prob
}

function New-Cfg {
    param(
        [string]$Tag,
        [hashtable]$Override = @{}
    )
    $Cfg = @{}
    foreach ($Key in $Base.Keys) {
        $Cfg[$Key] = $Base[$Key]
    }
    foreach ($Key in $Override.Keys) {
        $Cfg[$Key] = $Override[$Key]
    }
    $Cfg["Tag"] = $Tag
    return $Cfg
}

# Confirmation set from the screening stage. It keeps the search small enough
# to report while checking whether the best individual signals combine well.
$Configs = @(
    (New-Cfg "reference"),
    (New-Cfg "neighbor_early" @{ NeighborRatio = "0.15"; NeighborProbe = "0.12" }),
    (New-Cfg "neighbor_late" @{ NeighborRatio = "0.45"; NeighborProbe = "0.05" }),
    (New-Cfg "stag_400_2000" @{ Stag = "400,2000" }),
    (New-Cfg "stag_1000_5000" @{ Stag = "1000,5000" }),
    (New-Cfg "neighbor_early_alpha_005" @{ NeighborRatio = "0.15"; NeighborProbe = "0.12"; Alpha = "0.05" }),
    (New-Cfg "neighbor_early_gamma_020" @{ NeighborRatio = "0.15"; NeighborProbe = "0.12"; Gamma = "0.20" })
)

Write-Host "Experiment 1 confirmation"
Write-Host "  total configs: $($Configs.Count)"
Write-Host "  datasets: $Datasets"
Write-Host "  runs/value: $Runs | iterations: $Iterations | workers: $Workers"

foreach ($Cfg in $Configs) {
    if ($DryRun) {
        Write-Host "DRY-RUN $($Cfg.Tag): alpha=$($Cfg.Alpha) gamma=$($Cfg.Gamma) tau=$($Cfg.Tau) decay=$($Cfg.TauDecay) stag=$($Cfg.Stag) neighbor=$($Cfg.NeighborRatio)/$($Cfg.NeighborProbe)"
        continue
    }

    $env:MAIN_RESULTS_ROOT = "results/paper_experiments/exp1_confirm_calibration/$($Cfg.Tag)"
    if ($RunName.Trim()) {
        $env:MAIN_RUN_DIR = "results/paper_experiments/exp1_confirm_calibration/$($Cfg.Tag)/$RunName"
    }
    else {
        Remove-Item Env:MAIN_RUN_DIR -ErrorAction SilentlyContinue
    }
    $env:MAIN_ALNS_Q_ALPHA = $Cfg.Alpha
    $env:MAIN_ALNS_Q_GAMMA = $Cfg.Gamma
    $env:MAIN_ALNS_Q_TAU = $Cfg.Tau
    $env:MAIN_ALNS_Q_TAU_MIN = $Cfg.TauMin
    $env:MAIN_ALNS_Q_TAU_DECAY = $Cfg.TauDecay
    $env:MAIN_ALNS_Q_STAGNATION_BINS = $Cfg.Stag
    $env:MAIN_ALNS_Q_NEIGHBOR_ENABLE_RATIO = $Cfg.NeighborRatio
    $env:MAIN_ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB = $Cfg.NeighborProbe

    Write-Host "=== Experiment 1 confirmation: $($Cfg.Tag) ==="
    Write-Host "alpha=$($Cfg.Alpha) gamma=$($Cfg.Gamma) tau=$($Cfg.Tau) decay=$($Cfg.TauDecay) stag=$($Cfg.Stag) neighbor=$($Cfg.NeighborRatio)/$($Cfg.NeighborProbe)"
    python -u main.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
