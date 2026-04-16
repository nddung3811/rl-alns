# src/utils/plot_routes.py

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_routes(
    dataset,
    routes,
    title="Marine Debris Collection Routes",
    save_dir="results/figures",
    filename=None,
):
    """
    dataset: MarineDataset
    routes: List[List[int]]  (each sublist is a vessel route)
    """

    os.makedirs(save_dir, exist_ok=True)

    depot_lat = dataset.latitudes[0]
    depot_lon = dataset.longitudes[0]

    plt.figure(figsize=(8, 8))

    # Depot
    plt.scatter(depot_lon, depot_lat, c='red', s=200, marker='*', label='Depot')

    colors = plt.cm.get_cmap('tab20', len(routes))

    for k, route in enumerate(routes):
        if not route:
            continue

        lats = [depot_lat]
        lons = [depot_lon]

        for p in route:
            lats.append(dataset.latitudes[p])
            lons.append(dataset.longitudes[p])

        lats.append(depot_lat)
        lons.append(depot_lon)

        plt.plot(lons, lats, '-o', color=colors(k), label=f'Vessel {k+1}')

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()

    # ======================
    # SAVE FIGURE (NO SHOW)
    # ======================
    if filename is None:
        safe_title = (
            title.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )
        csv_name = dataset.csv_filename.replace(".csv", "")
        filename = f"{safe_title}_{csv_name}.png"
    filepath = os.path.join(save_dir, filename)

    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[Saved figure] {filepath}")
