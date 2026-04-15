# generate_matrices.py
# Automatically creates distance matrices for all marine debris datasets in data/

import os
import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
import config

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute great-circle distance between two points on Earth using the Haversine formula.
    Returns distance in kilometers.

    This is the exact distance metric required in the Marine Debris Collection Problem.
    """
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return config.EARTH_RADIUS_KM * c


def find_lat_lon_columns(columns):
    """Robustly find latitude and longitude column names."""
    cols_lower = [c.lower().replace("latitude", "lat") for c in columns]
    lat_col = next((c for c in columns if any(k in c.lower() for k in ["latitude", "lat"])), None)
    lon_col = next((c for c in columns if any(k in c.lower() for k in ["longitude", "lon"])), None)
    return lat_col, lon_col


def generate_distance_matrix(csv_path: str):
    """
    Load a dataset (with depot as first row) and compute full symmetric distance matrix.
    """
    print(f"Processing: {os.path.basename(csv_path)}")

    df = pd.read_csv(csv_path)

    # Find latitude and longitude columns
    lat_col, lon_col = find_lat_lon_columns(df.columns)
    if lat_col is None or lon_col is None:
        raise ValueError(f"Could not find latitude/longitude columns in {csv_path}")

    # Extract coordinates (depot is row 0 → index 0)
    coords = df[[lat_col, lon_col]].to_numpy()
    n = len(coords)

    # Initialize distance matrix
    dist_matrix = np.zeros((n, n), dtype=np.float64)

    # Compute distances
    for i in range(n):
        for j in range(i + 1, n):  # Symmetric matrix → compute only upper triangle
            distance = haversine_distance(coords[i, 0], coords[i, 1],
                                          coords[j, 0], coords[j, 1])
            dist_matrix[i, j] = distance
            dist_matrix[j, i] = distance
        # Diagonal remains 0.0 (same location)

    return dist_matrix, n


def save_matrix(dist_matrix, base_name, n_nodes):
    """Save distance matrix in requested format(s)."""
    os.makedirs(config.PREPROCESS_FOLDER, exist_ok=True)

    if config.OUTPUT_FORMAT in ["npy", "both"]:
        npy_path = os.path.join(config.PREPROCESS_FOLDER, f"distance_matrix_{base_name}.npy")
        np.save(npy_path, dist_matrix)
        print(f"  → Saved binary matrix ({n_nodes}×{n_nodes}): {npy_path}")

    if config.OUTPUT_FORMAT in ["txt", "both"]:
        txt_path = os.path.join(config.PREPROCESS_FOLDER, f"distance_matrix_{base_name}.txt")
        np.savetxt(txt_path, dist_matrix, fmt="%.4f", delimiter=" ")
        print(f"  → Saved text matrix ({n_nodes}×{n_nodes}): {txt_path}")


def main():
    if not os.path.exists(config.DATA_FOLDER):
        raise FileNotFoundError(f"Data folder not found: {config.DATA_FOLDER}")

    csv_files = [f for f in os.listdir(config.DATA_FOLDER) if f.lower().endswith(".csv")]
    if not csv_files:
        print("No CSV files found in data/ folder.")
        return

    print(f"Found {len(csv_files)} dataset(s). Generating distance matrices...\n")

    for csv_file in sorted(csv_files):
        csv_path = os.path.join(config.DATA_FOLDER, csv_file)

        # Extract clean base name (e.g., marine_debris_51_uniform.csv → 51_uniform)
        base_name = os.path.splitext(csv_file)[0].replace("marine_debris_", "")

        try:
            dist_matrix, n_nodes = generate_distance_matrix(csv_path)
            save_matrix(dist_matrix, base_name, n_nodes)
        except Exception as e:
            print(f"  Failed: {e}")

    print("\nAll distance matrices generated successfully!")


if __name__ == "__main__":
    main()