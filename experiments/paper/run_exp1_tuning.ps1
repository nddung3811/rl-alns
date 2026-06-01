param(
    [int]$Iterations = 20000,
    [int]$Runs = 3,
    [int]$BaseSeed = 20450806,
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
$env:MAIN_DATASETS = "val/100_normal/marine_debris_100_normal_03.csv,val/100_heterogeneous/marine_debris_100_heterogeneous_03.csv,val/100_clustered_outliers/marine_debris_100_clustered_outliers_03.csv"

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

# One-factor-at-a-time sensitivity analysis. Each row changes one RL-related
# parameter group from the reference setting to keep the tuning defensible.
$Configs = @(
    (New-Cfg "reference"),
    (New-Cfg "alpha_005" @{ Alpha = "0.05" }),
    (New-Cfg "alpha_012" @{ Alpha = "0.12" }),
    (New-Cfg "alpha_015" @{ Alpha = "0.15" }),
    (New-Cfg "gamma_020" @{ Gamma = "0.20" }),
    (New-Cfg "gamma_050" @{ Gamma = "0.50" }),
    (New-Cfg "gamma_060" @{ Gamma = "0.60" }),
    (New-Cfg "tau_080" @{ Tau = "0.80" }),
    (New-Cfg "tau_140" @{ Tau = "1.40" }),
    (New-Cfg "tau_160" @{ Tau = "1.60" }),
    (New-Cfg "decay_9990" @{ TauDecay = "0.9990" }),
    (New-Cfg "decay_9997" @{ TauDecay = "0.9997" }),
    (New-Cfg "decay_9998" @{ TauDecay = "0.9998" }),
    (New-Cfg "stag_600_3000" @{ Stag = "600,3000" }),
    (New-Cfg "stag_1000_5000" @{ Stag = "1000,5000" }),
    (New-Cfg "stag_1200_6000" @{ Stag = "1200,6000" }),
    (New-Cfg "neighbor_early" @{ NeighborRatio = "0.15"; NeighborProbe = "0.12" }),
    (New-Cfg "neighbor_late" @{ NeighborRatio = "0.45"; NeighborProbe = "0.05" })
)

Write-Host "Experiment 1 sensitivity tuning"
Write-Host "  total configs: $($Configs.Count)"

foreach ($Cfg in $Configs) {
    if ($DryRun) {
        Write-Host "DRY-RUN $($Cfg.Tag): alpha=$($Cfg.Alpha) gamma=$($Cfg.Gamma) tau=$($Cfg.Tau) decay=$($Cfg.TauDecay) stag=$($Cfg.Stag) neighbor=$($Cfg.NeighborRatio)/$($Cfg.NeighborProbe)"
        continue
    }

    $env:MAIN_RESULTS_ROOT = "results/paper_experiments/exp1_tuning/$($Cfg.Tag)"
    $env:MAIN_ALNS_Q_ALPHA = $Cfg.Alpha
    $env:MAIN_ALNS_Q_GAMMA = $Cfg.Gamma
    $env:MAIN_ALNS_Q_TAU = $Cfg.Tau
    $env:MAIN_ALNS_Q_TAU_MIN = $Cfg.TauMin
    $env:MAIN_ALNS_Q_TAU_DECAY = $Cfg.TauDecay
    $env:MAIN_ALNS_Q_STAGNATION_BINS = $Cfg.Stag
    $env:MAIN_ALNS_Q_NEIGHBOR_ENABLE_RATIO = $Cfg.NeighborRatio
    $env:MAIN_ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB = $Cfg.NeighborProbe

    Write-Host "=== Experiment 1 tuning: $($Cfg.Tag) ==="
    Write-Host "alpha=$($Cfg.Alpha) gamma=$($Cfg.Gamma) tau=$($Cfg.Tau) decay=$($Cfg.TauDecay) stag=$($Cfg.Stag) neighbor=$($Cfg.NeighborRatio)/$($Cfg.NeighborProbe)"
    python -u main.py
}





