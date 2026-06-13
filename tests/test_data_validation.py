"""Reject malformed routing inputs before they can poison feasibility/costs."""

import numpy as np
import pytest

import config
from src.utils.data_loader import MarineDataset


@pytest.fixture
def load_case(tmp_path, monkeypatch, dataset_small):
    frame = dataset_small.df.iloc[:3].copy()
    matrix = dataset_small.dist_mat[:3, :3].copy()
    monkeypatch.setattr(config, "DATA_FILE", str(tmp_path))
    monkeypatch.setattr(config, "DISTANCE_MATRIX_FILE", str(tmp_path))

    def load(changed_frame=None, changed_matrix=None):
        (frame if changed_frame is None else changed_frame).to_csv(tmp_path / "marine_debris_case.csv", index=False)
        np.save(tmp_path / "distance_matrix_case.npy", matrix if changed_matrix is None else changed_matrix)
        return MarineDataset("marine_debris_case.csv")

    return frame, matrix, load


@pytest.mark.parametrize("part,value,message", [
    ("latitude", np.nan, "finite"), ("longitude", np.inf, "finite"),
    ("latitude", 91., "bounds"), ("longitude", 181., "bounds"),
    ("weight", -1., "nonnegative"), ("collection_time", -1., "nonnegative"),
])
def test_invalid_numeric_input_is_rejected(load_case, part, value, message):
    frame, _, load = load_case
    column = next(c for c in frame if part in c.lower())
    frame.loc[1, column] = value
    with pytest.raises(ValueError, match=message):
        load(frame)


def test_missing_column_and_depot_only_are_rejected(load_case):
    frame, _, load = load_case
    column = next(c for c in frame if "weight" in c.lower())
    with pytest.raises(ValueError, match="Missing required"):
        load(frame.drop(columns=column))
    with pytest.raises(ValueError, match="at least one debris"):
        load(frame.iloc[:1])


def test_infinite_time_windows_are_rejected(load_case):
    frame, _, load = load_case
    frame.loc[1, "time_windows"] = "[1e309, 1e309]"
    with pytest.raises(ValueError, match="finite"):
        load(frame)


@pytest.mark.parametrize("value", [np.nan, np.inf, -1.])
def test_bad_distance_entries_are_rejected(load_case, value):
    _, matrix, load = load_case
    matrix[0, 1] = value
    with pytest.raises(ValueError, match="finite and nonnegative"):
        load(changed_matrix=matrix)


def test_bad_diagonal_and_complex_matrix_are_rejected(load_case):
    _, matrix, load = load_case
    matrix[0, 0] = 1.
    with pytest.raises(ValueError, match="diagonal"):
        load(changed_matrix=matrix)
    with pytest.raises(ValueError, match="real numeric"):
        load(changed_matrix=matrix.astype(complex))


def test_valid_directed_distances_are_supported(load_case):
    _, matrix, load = load_case
    matrix[0, 1] += 1.
    dataset = load(changed_matrix=matrix)
    assert dataset.dist_depot_to_point(1) != dataset.dist_point_to_depot(1)
