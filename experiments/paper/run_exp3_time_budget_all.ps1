param(
    [int]$Runs = 10,
    [int]$SecondsPerDebris = 5,
    [int]$MaxIterations = 100000000,
    [int]$BaseSeed = 20450806,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Algorithms = @("ALNS", "ALNS-Ada", "ALNS-Q")

foreach ($Algorithm in $Algorithms) {
    Write-Host "=== Experiment 3 time budget: starting $Algorithm ==="
    & $PSScriptRoot\run_exp3_time_budget.ps1 `
        -Algorithm $Algorithm `
        -Runs $Runs `
        -SecondsPerDebris $SecondsPerDebris `
        -MaxIterations $MaxIterations `
        -BaseSeed $BaseSeed `
        -DryRun:$DryRun
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "=== Experiment 3 time budget completed for all algorithms ==="
