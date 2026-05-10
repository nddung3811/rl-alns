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

        lat_col = next(c for c in df.columns if "latitude" in c.lower())
        lon_col = next(c for c in df.columns if "longitude" in c.lower())
        self.latitudes = df[lat_col].values
        self.longitudes = df[lon_col].values
        self.coords = list(zip(self.latitudes, self.longitudes))

        w_col = next(c for c in df.columns if "weight" in c.lower())
        s_col = next(c for c in df.columns if "collection_time" in c.lower() or "service" in c.lower())
        self.weights = df[w_col].values
        self.service_times = df[s_col].values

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
        self.dist_mat = np.load(dist_path)
        self.n_points = len(df)

        if self.dist_mat.shape != (self.n_points, self.n_points):
            raise ValueError("Distance matrix size mismatch")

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
