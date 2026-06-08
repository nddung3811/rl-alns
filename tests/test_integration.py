"""Integration checks for the documented sequential Experiment-3 workflow."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_SCRIPTS = REPO_ROOT / "experiments" / "paper"


def test_exp3_all_runner_invokes_resumable_python_protocol():
    content = (PAPER_SCRIPTS / "run_exp3_time_budget_all.ps1").read_text(encoding="utf-8")

    assert "scripts/run_exp3_time_budget.py" in content
    assert "--overwrite" in content
    assert "foreach ($Algorithm" not in content


def test_exp3_runner_is_sequential_only():
    content = (PAPER_SCRIPTS / "run_exp3_time_budget.ps1").read_text(encoding="utf-8")

    assert "ChunkIndex" not in content
    assert "ChunkCount" not in content
    assert "MAIN_RUN_MODE" not in content
    assert "exp3_time_budget/sequential/$Slug" in content
    assert "[int]$SecondsPerDebris = 5" in content


def test_exp3_python_runner_orders_instance_then_algorithm_then_seed():
    content = (REPO_ROOT / "scripts" / "run_exp3_time_budget.py").read_text(encoding="utf-8")

    dataset_loop = content.index("for dataset_name in datasets:")
    algorithm_loop = content.index("for algorithm_name in algorithms:", dataset_loop)
    seed_loop = content.index("for run_id in range(1, args.runs + 1):", algorithm_loop)
    assert dataset_loop < algorithm_loop < seed_loop
    assert "load_done_set(all_runs_csv)" in content
    assert "write_run_row(all_runs_csv, run_data)" in content


def test_main_parallel_execution_is_worker_gated():
    content = (REPO_ROOT / "main.py").read_text(encoding="utf-8")

    assert "MAIN_RUN_MODE" not in content
    assert "parallel_by_seed" not in content
    assert 'os.getenv("MAIN_WORKERS", "1")' in content
    assert 'mode = "sequential" if workers == 1 else f"multiprocess workers={workers}"' in content
    assert "ProcessPoolExecutor" in content
    assert "as_completed" in content


def test_documented_exp3_scripts_exist():
    expected = {
        "clear_selected_param_overrides.ps1",
        "run_exp1_common_tuning.ps1",
        "run_exp1_ada_rho_tuning.ps1",
        "run_exp1_q_tuning.ps1",
        "run_exp1_tuning.ps1",
        "run_exp1_confirm.ps1",
        "run_exp3_quality.ps1",
        "run_exp3_quality_all.ps1",
        "run_exp3_time_budget.ps1",
        "run_exp3_time_budget_all.ps1",
        "run_exp4_ablation.ps1",
    }

    assert expected <= {path.name for path in PAPER_SCRIPTS.glob("*.ps1")}


def test_exp3_reads_selected_params_from_config():
    content = (REPO_ROOT / "scripts" / "run_exp3_time_budget.py").read_text(encoding="utf-8")

    assert 'os.environ.pop(name, None)' in content
    assert 'os.environ["MAIN_ALNS_COMMON_INITIAL_TEMPERATURE"]' not in content
    assert 'os.environ["MAIN_ALNS_ADA_RHO"]' not in content
    assert 'os.environ["MAIN_ALNS_Q_ALPHA"]' not in content


def test_main_exposes_only_three_operator_selection_policies():
    content = (REPO_ROOT / "main.py").read_text(encoding="utf-8")

    assert 'DEFAULT_ALGORITHMS = ("ALNS", "ALNS-Ada", "ALNS-Q")' in content
    for unsupported in (
        "RL-TrainValTest",
        "MMAS-ACO",
        "DPO-Inspired",
        "NN-Greedy",
        "NS-MCF-Adapted",
        "NS-LA-Adapted",
    ):
        assert unsupported not in content


def test_exp1_confirmation_uses_independent_calibration_instance():
    content = (PAPER_SCRIPTS / "run_exp1_confirm.ps1").read_text(encoding="utf-8")

    assert "train/100_heterogeneous/marine_debris_100_heterogeneous_04.csv" in content
    assert "exp1_confirm_calibration" in content
    assert "test/100_heterogeneous/marine_debris_100_heterogeneous_01.csv" not in content


def test_exp1_uses_fixed_iteration_budget():
    for script_name in (
        "run_exp1_common_tuning.ps1",
        "run_exp1_ada_rho_tuning.ps1",
        "run_exp1_q_tuning.ps1",
        "run_exp1_confirm.ps1",
    ):
        content = (PAPER_SCRIPTS / script_name).read_text(encoding="utf-8")
        assert "[int]$Iterations = 20000" in content
        assert "Remove-Item Env:MAIN_TIME_LIMIT_SECONDS" in content
        assert "Remove-Item Env:MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS" in content
        assert "TimeLimitSeconds" not in content


def test_protocol_logs_sparse_exp3_convergence_by_default():
    content = (PAPER_SCRIPTS / "README.md").read_text(encoding="utf-8")
    runner = (PAPER_SCRIPTS / "run_exp3_time_budget_all.ps1").read_text(encoding="utf-8")

    assert "run_exp2_convergence" not in content
    assert "convergence traces" in content
    assert "first iteration" in content
    assert "operator_stats.csv" in content
    assert '$env:MAIN_WRITE_HISTORY = "true"' in runner
    assert '$env:MAIN_WRITE_OPERATOR_STATS = "true"' in runner


def test_exp4_operator_summary_uses_aggregate_operator_stats():
    content = (REPO_ROOT / "scripts" / "summarize_exp4_operator_behavior.py").read_text(encoding="utf-8")

    assert "operator_stats.csv" in content
    assert "cost_history.csv" not in content
