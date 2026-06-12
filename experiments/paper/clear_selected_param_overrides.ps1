# Force paper workflows to read frozen defaults from config.py. Tuning runners
# set only the parameter currently being swept after sourcing this file.
$Names = @(
    "MAIN_ALNS_COMMON_INITIAL_TEMPERATURE",
    "MAIN_ALNS_COMMON_COOLING_RATE",
    "MAIN_ALNS_COMMON_RESTART_STAGNATION",
    "MAIN_ALNS_COMMON_RESTART_TEMPERATURE_FLOOR",
    "MAIN_ALNS_COMMON_ELITE_SIZE",
    "MAIN_DESTROY_Q_MIN_ABS",
    "MAIN_DESTROY_Q_MAX_ABS",
    "MAIN_ALNS_ADA_RHO",
    "MAIN_ALNS_Q_ALPHA",
    "MAIN_ALNS_Q_GAMMA",
    "MAIN_ALNS_Q_TAU",
    "MAIN_ALNS_Q_TAU_MIN",
    "MAIN_ALNS_Q_TAU_DECAY",
    "MAIN_ALNS_Q_STAGNATION_BINS",
    "MAIN_ALNS_Q_SCHEDULE_ITERATIONS",
    "MAIN_ALNS_Q_NEIGHBOR_ENABLE_RATIO",
    "MAIN_ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB"
)

foreach ($Name in $Names) {
    Remove-Item "Env:$Name" -ErrorAction SilentlyContinue
}
