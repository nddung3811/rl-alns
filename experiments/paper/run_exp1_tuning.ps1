param(
    [int]$TimeLimitSeconds = 120,
    [int]$Runs = 5,
    [int]$MaxIterations = 100000000,
    [int]$BaseSeed = 20450806,
    [switch]$DryRun
)

# Backward-compatible entry point. RL-specific tuning is now Exp1-C.
& "$PSScriptRoot\run_exp1_q_tuning.ps1" `
    -TimeLimitSeconds $TimeLimitSeconds `
    -Runs $Runs `
    -MaxIterations $MaxIterations `
    -BaseSeed $BaseSeed `
    -DryRun:$DryRun
