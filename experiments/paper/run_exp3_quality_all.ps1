param(
    [int]$Iterations = 20000,
    [int]$Runs = 10,
    [int]$BaseSeed = 20450806,
    [int]$Workers = 4
)

$ErrorActionPreference = "Stop"
$Algorithms = @("ALNS", "ALNS-Ada", "ALNS-Q")

foreach ($Alg in $Algorithms) {
    Write-Host "=== Experiment 3 quality: starting $Alg ==="
    & $PSScriptRoot\run_exp3_quality.ps1 `
        -Algorithm $Alg `
        -Iterations $Iterations `
        -Runs $Runs `
        -BaseSeed $BaseSeed `
        -Workers $Workers
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "=== Experiment 3 quality completed for all algorithms ==="
