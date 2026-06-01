param(
    [int]$Iterations = 20000,
    [int]$Runs = 10,
    [int]$BaseSeed = 20450830,
    [string]$Datasets = "train/100_heterogeneous/marine_debris_100_heterogeneous_04.csv",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo

$env:MAIN_DATA_FILE = "benchmark_marine_debris/datasets"
$env:MAIN_DISTANCE_MATRIX_FILE = "benchmark_marine_debris/distance"
$env:MAIN_ALGORITHMS = "ALNS-Q"
$env:MAIN_NUM_RUNS = "$Runs"
$env:MAIN_ITERATIONS = "$Iterations"
Remove-Item Env:MAIN_TIME_LIMIT_SECONDS -ErrorAction SilentlyContinue
Remove-Item Env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS -ErrorAction SilentlyContinue
$env:MAIN_BASE_SEED = "$BaseSeed"
$env:MAIN_DATASETS = $Datasets

$Base = @{
    Alpha = "0.10"
    Gamma = "0.40"
    Tau = "1.20"
    TauMin = "0.50"
    TauDecay = "0.9995"
    Stag = "800,4000"
    NeighborRatio = "0.30"
    NeighborProbe = "0.08"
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
    (New-Cfg "stag_600_3000" @{ Stag = "600,3000" }),
    (New-Cfg "neighbor_early_stag_600_3000" @{ NeighborRatio = "0.15"; NeighborProbe = "0.12"; Stag = "600,3000" }),
    (New-Cfg "neighbor_early_alpha_005" @{ NeighborRatio = "0.15"; NeighborProbe = "0.12"; Alpha = "0.05" }),
    (New-Cfg "neighbor_early_gamma_020" @{ NeighborRatio = "0.15"; NeighborProbe = "0.12"; Gamma = "0.20" })
)

Write-Host "Experiment 1 confirmation"
Write-Host "  total configs: $($Configs.Count)"
Write-Host "  datasets: $Datasets"

foreach ($Cfg in $Configs) {
    if ($DryRun) {
        Write-Host "DRY-RUN $($Cfg.Tag): alpha=$($Cfg.Alpha) gamma=$($Cfg.Gamma) tau=$($Cfg.Tau) decay=$($Cfg.TauDecay) stag=$($Cfg.Stag) neighbor=$($Cfg.NeighborRatio)/$($Cfg.NeighborProbe)"
        continue
    }

    $env:MAIN_RESULTS_ROOT = "results/paper_experiments/exp1_confirm_calibration/$($Cfg.Tag)"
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
}




