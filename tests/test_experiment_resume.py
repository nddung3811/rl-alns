"""Prevent a resumed run from mixing seeds or time budgets."""

import csv
import subprocess
import sys

import pytest

from scripts.run_exp3_time_budget import load_done_set
from src.core.utils import stabilize_seed


def write_result(path, **overrides):
    key = ("test/10_normal/example.csv", "ALNS-Q", 1)
    row = dict(
        dataset=key[0], algorithm=key[1], run_id=key[2],
        run_seed=stabilize_seed(*key, base_seed=42),
        n_debris=10, time_limit_seconds="1.0000",
    )
    row.update(overrides)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    return key


def test_same_protocol_can_resume(tmp_path):
    path = tmp_path / "all_runs.csv"
    key = write_result(path)
    assert load_done_set(path, base_seed=42, seconds_per_debris=0.1) == {key}


@pytest.mark.parametrize("overrides", [
    {"run_seed": "100"}, {"time_limit_seconds": "2.0000"},
    {"time_limit_seconds": "nan"}, {"run_id": ""},
])
def test_incompatible_or_interrupted_results_fail_before_resume(tmp_path, overrides):
    path = tmp_path / "all_runs.csv"
    write_result(path, **overrides)
    with pytest.raises(ValueError, match="incompatible or incomplete row 2"):
        load_done_set(path, base_seed=42, seconds_per_debris=0.1)


@pytest.mark.parametrize("budget", ["nan", "inf", "-inf"])
def test_cli_rejects_nonfinite_time_budgets(budget):
    result = subprocess.run(
        [sys.executable, "scripts/run_exp3_time_budget.py", "--dry-run",
         f"--seconds-per-debris={budget}"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "must be positive and finite" in result.stderr
