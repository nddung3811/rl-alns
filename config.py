import os

RESULTS_ALGORITHM_PARAMS = "results/algorithm_params"
LIST_NUMBER_OF_VESSELS = [3]
LIST_NUMBER_OF_DEBRIS = [20]
LIST_DISTRIBUTION = ["exponential"]

DATA_FILE = os.environ.get("MAIN_DATA_FILE", "benchmark_marine_debris/datasets")
DISTANCE_MATRIX_FILE = os.environ.get("MAIN_DISTANCE_MATRIX_FILE", "benchmark_marine_debris/distance")
OUTPUT_FILE = "results/results_50.csv"

DATA_FOLDER = DATA_FILE
PREPROCESS_FOLDER = DISTANCE_MATRIX_FILE
OUTPUT_FORMAT = "npy"

# Earth radius in kilometers used consistently by this implementation.
EARTH_RADIUS_KM = 6373.0

# Study area center (example: North Sea)
CENTER_LAT = 54.0
CENTER_LON = 2.5
AREA_RADIUS_KM = 350

# Fixed depot (port) location - will be row 1 in the CSV
DEPOT_LAT = 53.5511
DEPOT_LON = 0.0800

# Debris properties
WEIGHT_RANGE = (1.0, 8.0)
SERVICE_TIME_RANGE = (0.35, 1.6)

# Time window settings
TW_START_MEAN = 7.0
TW_DURATION_MEAN = 3.5
TW_JITTER = 2.0
WORK_START_TIME = 8.0


# =============================================================================
# Calibrated synthetic cost parameters for this implementation.
# They are not a verbatim reproduction of the parameters in the reference study.
# =============================================================================
FUEL_COST_PER_LITER = 1.0

# Fuel consumption rate in liters per ton per kilometer.
# This synthetic setting is reported explicitly in the thesis.
FUEL_CONSUMPTION_RATE = 0.00075

# =============================================================================
# Fleet configuration
# =============================================================================
BASE_FLEET = {
    "id": 1,
    "capacity_tons": 30.0,
    "speed_kmh": 24.0,
    "fuel_tank_liters": 8000.0,
    "light_displacement_tons": 200.0,
    "labor_cost_per_hour": 50.0,
    "rental_cost_per_used_vessel": 300.0,
    "insurance_cost_per_used_vessel": 150.0,
}

FLEET_TEMPLATES = [
    {
        "capacity_tons": 24.0,
        "speed_kmh": 27.0,
        "fuel_tank_liters": 7000.0,
        "light_displacement_tons": 180.0,
        "labor_cost_per_hour": 54.0,
        "rental_cost_per_used_vessel": 280.0,
        "insurance_cost_per_used_vessel": 140.0,
    },
    {
        "capacity_tons": 28.0,
        "speed_kmh": 25.0,
        "fuel_tank_liters": 7600.0,
        "light_displacement_tons": 195.0,
        "labor_cost_per_hour": 52.0,
        "rental_cost_per_used_vessel": 300.0,
        "insurance_cost_per_used_vessel": 150.0,
    },
    {
        "capacity_tons": 32.0,
        "speed_kmh": 23.0,
        "fuel_tank_liters": 8200.0,
        "light_displacement_tons": 210.0,
        "labor_cost_per_hour": 49.0,
        "rental_cost_per_used_vessel": 325.0,
        "insurance_cost_per_used_vessel": 160.0,
    },
    {
        "capacity_tons": 36.0,
        "speed_kmh": 21.0,
        "fuel_tank_liters": 9000.0,
        "light_displacement_tons": 230.0,
        "labor_cost_per_hour": 47.0,
        "rental_cost_per_used_vessel": 345.0,
        "insurance_cost_per_used_vessel": 170.0,
    },
]


def compute_num_vessels(num_debris: int):
    override = os.environ.get("MAIN_FLEET_COUNT_OVERRIDE", "").strip()
    if override:
        return max(1, int(override))

    if num_debris <= 30:
        return 5

    if num_debris <= 60:
        return 8

    if num_debris <= 80:
        return 11

    if num_debris <= 120:
        return 16
    if num_debris <= 220:
        return 32
    # fallback
    return max(4, int(num_debris / 8))


def select_fleet_by_debris(num_debris):

    K = compute_num_vessels(num_debris)
    capacity_scale = float(os.environ.get("MAIN_FLEET_CAPACITY_SCALE", "1.0"))
    fixed_cost_scale = float(os.environ.get("MAIN_FLEET_FIXED_COST_SCALE", "1.0"))
    labor_cost_scale = float(os.environ.get("MAIN_FLEET_LABOR_COST_SCALE", "1.0"))
    fuel_tank_scale = float(os.environ.get("MAIN_FLEET_FUEL_TANK_SCALE", "1.0"))

    fleets = []

    for i in range(K):
        template = FLEET_TEMPLATES[i % len(FLEET_TEMPLATES)]
        f = BASE_FLEET.copy()
        f.update(template)
        f["id"] = i + 1
        f["capacity_tons"] *= capacity_scale
        f["fuel_tank_liters"] *= fuel_tank_scale
        f["rental_cost_per_used_vessel"] *= fixed_cost_scale
        f["insurance_cost_per_used_vessel"] *= fixed_cost_scale
        f["labor_cost_per_hour"] *= labor_cost_scale

        fleets.append(f)

    return fleets
BIG_M = 1e6
INFEASIBLE_PENALTY = 1e12


def _env_int(default, *names):
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            return int(raw)
    return default


def _env_float(default, *names):
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            return float(raw)
    return default


def _env_bool(default, *names):
    for name in names:
        raw = os.environ.get(name, "").strip().lower()
        if raw:
            if raw in {"1", "true", "yes", "on"}:
                return True
            if raw in {"0", "false", "no", "off"}:
                return False
            raise ValueError(f"Invalid boolean value for {name}: {raw}")
    return default


# Selected paper parameters. Update only these three blocks after Experiment 1.
# Experiment scripts read them as the single source of truth.
SELECTED_ALNS_COMMON_CONFIG = {
    "elite_size": 5,
    "initial_temperature": 4000.0,
    "cooling_rate": 0.9990,
    "restart_stagnation": 600,
    "restart_temperature_floor": 250.0,
    "destroy_q_min_abs": 5,
    "destroy_q_max_abs": 9,
}

SELECTED_ALNS_ADA_CONFIG = {
    "rho": 0.20,
}

SELECTED_ALNS_Q_CONFIG = {
    "alpha": 0.10,
    "gamma": 0.40,
    "tau": 0.80,
    "tau_min": 0.50,
    "tau_decay": 0.9995,
    "stagnation_bins": (600, 3000),
    "schedule_iterations": 20000,
    "warmup_iterations": 2000,
    "neighbor_enable_ratio": 0.30,
    "neighbor_early_probe_prob": 0.08,
}


# Effective parameters may be overridden temporarily by tuning scripts.
ALNS_COMMON_CONFIG = {
    "elite_size": _env_int(SELECTED_ALNS_COMMON_CONFIG["elite_size"], "MAIN_ALNS_COMMON_ELITE_SIZE"),
    "initial_temperature": _env_float(SELECTED_ALNS_COMMON_CONFIG["initial_temperature"], "MAIN_ALNS_COMMON_INITIAL_TEMPERATURE"),
    "cooling_rate": _env_float(SELECTED_ALNS_COMMON_CONFIG["cooling_rate"], "MAIN_ALNS_COMMON_COOLING_RATE"),
    "restart_stagnation": _env_int(SELECTED_ALNS_COMMON_CONFIG["restart_stagnation"], "MAIN_ALNS_COMMON_RESTART_STAGNATION"),
    "restart_temperature_floor": _env_float(SELECTED_ALNS_COMMON_CONFIG["restart_temperature_floor"], "MAIN_ALNS_COMMON_RESTART_TEMPERATURE_FLOOR"),
}

ALNS_BASE_CONFIG = {
    **ALNS_COMMON_CONFIG,
    "iterations": _env_int(20000, "MAIN_ALNS_ITERATIONS", "MAIN_ITERATIONS"),
}

ALNS_ADA_CONFIG = {
    **ALNS_COMMON_CONFIG,
    "rho": _env_float(SELECTED_ALNS_ADA_CONFIG["rho"], "MAIN_ALNS_ADA_RHO"),
    "iterations": _env_int(20000, "MAIN_ALNS_ADA_ITERATIONS", "MAIN_ALNS_ITERATIONS", "MAIN_ITERATIONS"),
}

# Destroy intensity candidates used by classic/adaptive ALNS.
ALNS_DESTROY_STRENGTHS = [0.10, 0.15, 0.20, 0.25]

DESTROY_Q_MIN_ABS = _env_int(SELECTED_ALNS_COMMON_CONFIG["destroy_q_min_abs"], "MAIN_DESTROY_Q_MIN_ABS")
DESTROY_Q_MAX_ABS = _env_int(SELECTED_ALNS_COMMON_CONFIG["destroy_q_max_abs"], "MAIN_DESTROY_Q_MAX_ABS")

ALNS_Q_SELECTOR_CONFIG = {
    "alpha": _env_float(SELECTED_ALNS_Q_CONFIG["alpha"], "MAIN_ALNS_Q_ALPHA"),
    "gamma": _env_float(SELECTED_ALNS_Q_CONFIG["gamma"], "MAIN_ALNS_Q_GAMMA"),
    "tau": _env_float(SELECTED_ALNS_Q_CONFIG["tau"], "MAIN_ALNS_Q_TAU"),
    "tau_min": _env_float(SELECTED_ALNS_Q_CONFIG["tau_min"], "MAIN_ALNS_Q_TAU_MIN"),
    "tau_decay": _env_float(SELECTED_ALNS_Q_CONFIG["tau_decay"], "MAIN_ALNS_Q_TAU_DECAY"),
}

ALNS_Q_CONFIG = {
    **ALNS_COMMON_CONFIG,
    "iterations": _env_int(20000, "MAIN_ALNS_Q_ITERATIONS", "MAIN_ITERATIONS"),
    "restart_tau": 0.30,
    "stagnation_bins": SELECTED_ALNS_Q_CONFIG["stagnation_bins"],
    "schedule_iterations": _env_int(SELECTED_ALNS_Q_CONFIG["schedule_iterations"], "MAIN_ALNS_Q_SCHEDULE_ITERATIONS"),
    "warmup_iterations": _env_int(SELECTED_ALNS_Q_CONFIG["warmup_iterations"], "MAIN_ALNS_Q_WARMUP_ITERATIONS"),
    "exhausted_window": 500,
    "exhausted_accept_rate": 0.12,
    "topology_blocked_reject_rate": 0.70,
    "plateau_fake_exploit_penalty": 0.25,
    "topology_bridge_reward": 0.35,
    "vessel_drop_reward": 3.2,
    "vessel_increase_penalty": 1.0,
    "vessel_drop_accept_relax": 0.06,
    "soft_infeasible_max_steps": 25,
    "soft_infeasible_tw_hours": 0.50,
    "soft_infeasible_overload_ratio": 0.03,
    "strategic_infeasible_tw_hours": 2.00,
    "strategic_infeasible_overload_ratio": 0.05,
    "strategic_infeasible_cost_ratio": 2.50,
    "strategic_bridge_accept_prob": 0.75,
    "strategic_infeasible_temp_mult": 2.00,
    "bridge_progress_temp_mult": 1.25,
    "compact_repair_steps": 5,
    # RL-only rollout used after a route-consolidating action creates a
    # near-recoverable infeasible bridge. Classic/adaptive ALNS do not use it.
    "bridge_recovery_enabled": True,
    "bridge_recovery_steps": 5,
    "bridge_recovery_tw_hours": 2.0,
    "bridge_recovery_overload_ratio": 0.03,
    "bridge_recovery_min_progress": 0.05,
    "bridge_recovery_max_no_progress": 2,
    "bridge_fail_refine_steps": 180,
    "bridge_fail_threshold": 2,
    "route_chain_max_eject": 5,
    "route_chain_candidate_routes": 4,
    "route_rebuild_min_routes": 2,
    "route_rebuild_max_routes": 4,
    "no_drop_refine_steps": 1200,
    "reward_clip_low": -6.0,
    "reward_clip_high": 12.0,
}


def _override_alns_q_from_env():
    """Allow experiment scripts to tune RL search parameters without editing code."""
    overrides = {
        "MAIN_ALNS_Q_VESSEL_DROP_REWARD": ("vessel_drop_reward", float),
        "MAIN_ALNS_Q_VESSEL_INCREASE_PENALTY": ("vessel_increase_penalty", float),
        "MAIN_ALNS_Q_TOPOLOGY_BRIDGE_REWARD": ("topology_bridge_reward", float),
        "MAIN_ALNS_Q_PLATEAU_FAKE_EXPLOIT_PENALTY": ("plateau_fake_exploit_penalty", float),
        "MAIN_ALNS_Q_SOFT_STEPS": ("soft_infeasible_max_steps", int),
        "MAIN_ALNS_Q_SOFT_TW": ("soft_infeasible_tw_hours", float),
        "MAIN_ALNS_Q_SOFT_OVER": ("soft_infeasible_overload_ratio", float),
        "MAIN_ALNS_Q_STRATEGIC_TW": ("strategic_infeasible_tw_hours", float),
        "MAIN_ALNS_Q_STRATEGIC_OVER": ("strategic_infeasible_overload_ratio", float),
        "MAIN_ALNS_Q_STRATEGIC_ACCEPT_PROB": ("strategic_bridge_accept_prob", float),
        "MAIN_ALNS_Q_BRIDGE_RECOVERY_STEPS": ("bridge_recovery_steps", int),
        "MAIN_ALNS_Q_NO_DROP_REFINE_STEPS": ("no_drop_refine_steps", int),
        "MAIN_ALNS_Q_SCHEDULE_ITERATIONS": ("schedule_iterations", int),
        "MAIN_ALNS_Q_WARMUP_ITERATIONS": ("warmup_iterations", int),
    }
    for env_name, (key, caster) in overrides.items():
        raw = os.environ.get(env_name, "").strip()
        if raw:
            ALNS_Q_CONFIG[key] = caster(raw)

    raw_bins = os.environ.get("MAIN_ALNS_Q_STAGNATION_BINS", "").strip()
    if raw_bins:
        left, right = raw_bins.replace(";", ",").split(",", 1)
        ALNS_Q_CONFIG["stagnation_bins"] = (int(left), int(right))


_override_alns_q_from_env()

# Bật destroy neighbor_graph sau một phần chặng chạy (0.0 -> bật ngay, 1.0 -> gần cuối mới bật)
ALNS_Q_NEIGHBOR_ENABLE_RATIO = _env_float(SELECTED_ALNS_Q_CONFIG["neighbor_enable_ratio"], "MAIN_ALNS_Q_NEIGHBOR_ENABLE_RATIO")
# Trước mốc bật chính thức, thỉnh thoảng ép 1 bước neighbor để Q có dữ liệu học sớm.
ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB = _env_float(SELECTED_ALNS_Q_CONFIG["neighbor_early_probe_prob"], "MAIN_ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB")
PROGRESS_LOG_EVERY = int(os.environ.get("MAIN_PROGRESS_LOG_EVERY", os.environ.get("PROGRESS_LOG_EVERY", "500")))

# Experiment-4 ablation switches. Defaults preserve the tuned Exp3 behavior.
# Each ablation script disables exactly one mechanism to keep comparisons
# interpretable.
ALNS_Q_ABLATION_CONFIG = {
    "use_q_values": _env_bool(True, "MAIN_ALNS_Q_USE_Q_VALUES"),
    "use_bridge": _env_bool(True, "MAIN_ALNS_Q_USE_BRIDGE"),
    "use_neighbor": _env_bool(True, "MAIN_ALNS_Q_USE_NEIGHBOR"),
    "use_compact_state": _env_bool(True, "MAIN_ALNS_Q_USE_COMPACT_STATE"),
    "use_pressure_state": _env_bool(True, "MAIN_ALNS_Q_USE_PRESSURE_STATE"),
}


