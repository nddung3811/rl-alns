param(
    [int]$Runs = 10,
    [int]$SecondsPerDebris = 5,
    [int]$MaxIterations = 100000000,
    [int]$BaseSeed = 20450806,
    [switch]$Overwrite,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo

$PythonArgs = @(
    "-u",
    "scripts/run_exp3_time_budget.py",
    "--runs", "$Runs",
    "--seconds-per-debris", "$SecondsPerDebris",
    "--max-iterations", "$MaxIterations",
    "--base-seed", "$BaseSeed"
)
if ($Overwrite) {
    $PythonArgs += "--overwrite"
}
if ($DryRun) {
    $PythonArgs += "--dry-run"
}

python @PythonArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
