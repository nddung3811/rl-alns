param(
    [int]$Runs = 20,
    [int]$SecondsPerDebris = 5,
    [int]$MaxIterations = 100000000,
    [int]$BaseSeed = 20450806,
    [int]$Workers = 4,
    [switch]$Overwrite,
    [switch]$DryRun,
    [switch]$SkipSummary
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
$env:MAIN_WRITE_HISTORY = "true"
$env:MAIN_WRITE_OPERATOR_STATS = "true"
$env:MAIN_PROGRESS_LOG_EVERY = "$MaxIterations"
$env:MAIN_PRINT_ALNS_Q_CONFIG = "false"

$PythonArgs = @(
    "-u",
    "scripts/run_exp3_time_budget.py",
    "--runs", "$Runs",
    "--seconds-per-debris", "$SecondsPerDebris",
    "--max-iterations", "$MaxIterations",
    "--base-seed", "$BaseSeed",
    "--workers", "$Workers"
)
if ($Overwrite) {
    $PythonArgs += "--overwrite"
}
if ($DryRun) {
    $PythonArgs += "--dry-run"
}
if ($SkipSummary) {
    $PythonArgs += "--skip-summary"
}

python @PythonArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
