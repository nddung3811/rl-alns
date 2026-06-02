"""Integration checks for the documented sequential Experiment-3 workflow."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_SCRIPTS = REPO_ROOT / "experiments" / "paper"


def test_exp3_all_runner_lists_main_algorithms_in_order():
    content = (PAPER_SCRIPTS / "run_exp3_time_budget_all.ps1").read_text(encoding="utf-8")

    assert '$Algorithms = @("ALNS", "ALNS-Ada", "ALNS-Q")' in content
    assert "run_exp3_time_budget.ps1" in content


def test_exp3_runner_is_sequential_only():
    content = (PAPER_SCRIPTS / "run_exp3_time_budget.ps1").read_text(encoding="utf-8")

    assert "ChunkIndex" not in content
    assert "ChunkCount" not in content
    assert "MAIN_RUN_MODE" not in content
    assert "exp3_time_budget/sequential/$Slug" in content
    assert "[int]$SecondsPerDebris = 5" in content


def test_main_has_no_parallel_execution_mode():
    content = (REPO_ROOT / "main.py").read_text(encoding="utf-8")

    assert "MAIN_RUN_MODE" not in content
    assert "parallel_by_seed" not in content
    assert "ProcessPoolExecutor" not in content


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
    content = (PAPER_SCRIPTS / "run_exp3_time_budget.ps1").read_text(encoding="utf-8")

    assert "clear_selected_param_overrides.ps1" in content
    assert "MAIN_ALNS_COMMON_INITIAL_TEMPERATURE =" not in content
    assert "MAIN_ALNS_ADA_RHO =" not in content
    assert "MAIN_ALNS_Q_ALPHA =" not in content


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


def test_protocol_integrates_convergence_into_exp3():
    content = (PAPER_SCRIPTS / "README.md").read_text(encoding="utf-8")

    assert "run_exp2_convergence" not in content
    assert "convergence histories" in content
