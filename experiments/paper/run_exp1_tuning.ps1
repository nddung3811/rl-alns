param(
    [int]$Runs = 5,
    [int]$Iterations = 20000,
    [int]$BaseSeed = 20450806,
    [int]$Workers = 4,
    [string]$RunName = "",
    [switch]$DryRun
)

# Backward-compatible entry point. RL-specific tuning is now Exp1-C.
& "$PSScriptRoot\run_exp1_q_tuning.ps1" `
    -Runs $Runs `
    -Iterations $Iterations `
    -BaseSeed $BaseSeed `
    -Workers $Workers `
    -RunName $RunName `
    -DryRun:$DryRun
