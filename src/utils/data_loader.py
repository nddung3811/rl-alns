import os
import numpy as np
import pandas as pd
from ast import literal_eval
from typing import Dict, Any
from math import radians, sin, cos, sqrt, atan2

import config


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometers using Haversine formula."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return config.EARTH_RADIUS_KM * c


class MarineDataset:
    def __init__(self, csv_filename: str = None):

        # --------------------------------------------------
        # 1. Chọn CSV
        # --------------------------------------------------
        if csv_filename is None:
            files = sorted(
                f for f in os.listdir(config.DATA_FILE)
                if f.endswith(".csv")
            )
            if not files:
                raise FileNotFoundError("No CSV dataset found in data/")
            csv_filename = files[0]

        self.csv_filename = csv_filename
        csv_path = os.path.join(config.DATA_FILE, csv_filename)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(csv_path)

        # --------------------------------------------------
        # 2. Suy ra distance matrix
        # --------------------------------------------------
        csv_basename = os.path.basename(csv_filename)
        base_name = os.path.splitext(csv_basename)[0].replace("marine_debris_", "")
        dist_filename = f"distance_matrix_{base_name}.npy"
        dist_path = os.path.join(config.DISTANCE_MATRIX_FILE, dist_filename)
        if not os.path.exists(dist_path):
            raise FileNotFoundError(dist_path)

        # --------------------------------------------------
        # 3. Load CSV
        # --------------------------------------------------
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        self.df = df

        def find_column(*names):
            for column in df.columns:
                if any(name in column.lower() for name in names):
                    return column
            raise ValueError(f"Missing required dataset column: {' or '.join(names)}")

        lat_col = find_column("latitude")
        lon_col = find_column("longitude")
        self.latitudes = df[lat_col].values
        self.longitudes = df[lon_col].values
        self.coords = list(zip(self.latitudes, self.longitudes))

        w_col = find_column("weight")
        s_col = find_column("collection_time", "service")
        self.weights = df[w_col].values
        self.service_times = df[s_col].values

        if len(df) < 2:
            raise ValueError("Dataset must contain a depot and at least one debris point")
        for name, values in (
            ("latitude", self.latitudes), ("longitude", self.longitudes),
            ("weight", self.weights), ("service time", self.service_times),
        ):
            try:
                numeric = np.asarray(values, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Dataset {name} must be numeric") from exc
            if not np.isfinite(numeric).all():
                raise ValueError(f"Dataset {name} must be finite")
        self.latitudes = np.asarray(self.latitudes, dtype=float)
        self.longitudes = np.asarray(self.longitudes, dtype=float)
        self.weights = np.asarray(self.weights, dtype=float)
        self.service_times = np.asarray(self.service_times, dtype=float)
        if (np.abs(self.latitudes) > 90).any() or (np.abs(self.longitudes) > 180).any():
            raise ValueError("Dataset coordinates are outside latitude/longitude bounds")
        if (self.weights < 0).any() or (self.service_times < 0).any():
            raise ValueError("Dataset weights and service times must be nonnegative")
        self.coords = list(zip(self.latitudes, self.longitudes))

        if "time_windows" in df.columns:
            def parse_tw(x):
                if pd.isna(x) or str(x).strip() == "":
                    return 0.0, 999.0

                try:
                    a, b = literal_eval(str(x))
                    a = float(a)
                    b = float(b)
                except Exception as exc:
                    raise ValueError(f"Invalid time window value: {x}") from exc

                if not np.isfinite([a, b]).all():
                    raise ValueError("Time window endpoints must be finite")
                if b < a:
                    raise ValueError(f"Time window end before start: {x}")

                return a, b

            tw = df["time_windows"].apply(parse_tw)
            self.tw_start = tw.apply(lambda x: x[0]).values
            self.tw_end = tw.apply(lambda x: x[1]).values
        else:
            self.tw_start = np.zeros(len(df))
            self.tw_end = np.full(len(df), 999.0)

        # --------------------------------------------------
        # 4. Load distance matrix
        # --------------------------------------------------
        self.dist_mat = np.load(dist_path, allow_pickle=False)
        self.n_points = len(df)

        if self.dist_mat.shape != (self.n_points, self.n_points):
            raise ValueError("Distance matrix size mismatch")
        if not np.issubdtype(self.dist_mat.dtype, np.number) or np.iscomplexobj(self.dist_mat):
            raise ValueError("Distance matrix must contain real numeric distances")
        if not np.isfinite(self.dist_mat).all() or (self.dist_mat < 0).any():
            raise ValueError("Distance matrix must be finite and nonnegative")
        if not np.allclose(np.diag(self.dist_mat), 0.0, atol=1e-9, rtol=0):
            raise ValueError("Distance matrix diagonal must be zero")

        # --------------------------------------------------
        # 5. Depot & debris indices (CỰC KỲ QUAN TRỌNG)
        # --------------------------------------------------
        self.depot_idx = 0
        self.depot_coord = self.coords[self.depot_idx]

        # debris = 1..n-1 (KHÔNG tính depot)
        self.debris_indices = list(range(1, self.n_points))
        self.n_debris = len(self.debris_indices)

        # --------------------------------------------------
        # 6. Chọn fleet theo số điểm rác
        # --------------------------------------------------
        self.fleets = config.select_fleet_by_debris(self.n_debris)


    def dist_depot_to_point(self, j: int) -> float:
        """Distance from depot to debris point j (j >= 1)."""
        return self.dist_mat[self.depot_idx, j]

    def dist_point_to_depot(self, i: int) -> float:
        """Distance from debris point i to depot (i >= 1)."""
        return self.dist_mat[i, self.depot_idx]

    def dist_point_to_point(self, i: int, j: int) -> float:
        """Distance between two debris points (i, j >= 1)."""
        return self.dist_mat[i, j]

    def summary(self) -> Dict[str, Any]:
        return {
            "n_points": self.n_points,
            "n_debris": len(self.debris_indices),
            "depot_coord": self.depot_coord,
            "lat_range": (float(self.latitudes.min()), float(self.latitudes.max())),
            "lon_range": (float(self.longitudes.min()), float(self.longitudes.max())),
            "weight_range": (float(self.weights.min()), float(self.weights.max())),
            "service_time_range": (float(self.service_times.min()), float(self.service_times.max())),
            "tw_start_range": (float(self.tw_start.min()), float(self.tw_start.max())),
            "tw_end_range": (float(self.tw_end.min()), float(self.tw_end.max())),
        }


if __name__ == "__main__":
    ds = MarineDataset()
    print("Dataset summary:")
    for k, v in ds.summary().items():
        print(f"  {k}: {v}")
