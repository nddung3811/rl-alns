"""Pytest configuration and shared fixtures for regression tests."""

import os
import sys
import pytest

# Add repo to Python path
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)

# Change to repo root for working directory
os.chdir(repo_root)

from src.utils.data_loader import MarineDataset
import config


config.DATA_FILE = "benchmark_marine_debris/datasets"
config.DISTANCE_MATRIX_FILE = "benchmark_marine_debris/distance"


@pytest.fixture(scope="session")
def dataset_small():
    """Load small dataset (50 debris) for fast tests."""
    return MarineDataset("test/50_clustered_outliers/marine_debris_50_clustered_outliers_01.csv")


@pytest.fixture(scope="function")
def expected_result_schema():
    """Expected schema for solve() result."""
    return {
        "initial_solution",
        "initial_cost",
        "final_solution",
        "final_cost",
        "final_routes",
        "execution_time",
    }

