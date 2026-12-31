"""Petak segi enam untuk Beranda dan tantangan lima lokasi. Dipanggil oleh buat_data_peta.py."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from spklu import planning
from spklu.coverage import pick_sites
from spklu.network import FIRST_YEAR

HEX = 0.034  # jari-jari petak di peta Amerika, dalam satuan peta
PLAY_HEX = 2.7  # jari-jari petak tantangan, km
PLAY_SIZE = (150, 112)  # lebar dan tinggi papan tantangan, km
PIECES, REACH = 5, 10
CITIES = {
    "San Francisco": (37.62, -122.1),
    "Los Angeles": (34.0, -118.02),
    "New York": (40.78, -73.95),
    "Chicago": (41.88, -87.95),
}


def honeycomb(low, high, size: float) -> np.ndarray:
    """Titik tengah petak segi enam yang memenuhi sebuah kotak."""
    wide, tall = np.sqrt(3) * size, 1.5 * size
    rows = np.arange(low[1], high[1] + tall, tall)
    columns = np.arange(low[0], high[0] + wide, wide)
    return np.array([(x + wide / 2 * (i % 2), y) for i, y in enumerate(rows) for x in columns])


def inside(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Titik mana yang berada di dalam sebuah garis batas tertutup."""
    x, y = points.T
    result = np.zeros(len(points), dtype=bool)
    for (x1, y1), (x2, y2) in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        if y1 != y2:
            crossing = (y1 > y) != (y2 > y)
            result ^= crossing & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return result


def country(rings, stations_xy, year, zip_xy, lack, table, chosen_xy) -> list[list]:
    """Petak daratan: letak, kota, kekurangan, lokasi terpilih, dan stasiun per tahun."""
    corners = np.concatenate(rings)
    grid = honeycomb(corners.min(axis=0), corners.max(axis=0), HEX)
    land = np.zeros(len(grid), dtype=bool)
    for ring in rings:
        land |= inside(grid, ring)
    grid = grid[land]
    tree = cKDTree(grid)
    last = int(year.max()) - FIRST_YEAR
    opened = np.zeros((len(grid), last + 1), dtype=int)
    np.add.at(opened, (tree.query(stations_xy)[1], np.asarray(year) - FIRST_YEAR), 1)
    home = tree.query(zip_xy)[1]
    need = np.bincount(home, weights=lack, minlength=len(grid))
    picked = np.bincount(tree.query(chosen_xy)[1], minlength=len(grid))

    # Nama petak adalah kota dengan penduduk terbanyak di dalamnya, atau yang terdekat.
    people = pd.DataFrame({"home": home, "population": table["population"].to_numpy()})
    largest = people.groupby("home")["population"].idxmax()
    nearest = cKDTree(zip_xy).query(grid)[1]
    row = [int(largest.get(i, nearest[i])) for i in range(len(grid))]
    names = [f"{table['city'].iat[i]}, {table['state'].iat[i]}" for i in row]
    return [
        [
            round(x * 1000),
            round(y * 1000),
            name,
            round(float(short)),
            int(count),
            np.cumsum(years).tolist() if years.any() else 0,
        ]
        for (x, y), name, short, count, years in zip(grid, names, need, picked, opened, strict=True)
    ]


def challenge(name: str, latitude: float, longitude: float) -> dict:
    """Satu kota untuk tantangan, beserta lima lokasi terbaik yang terbukti tidak terkalahkan."""
    table, lack = planning.base_table(), planning.unmet(REACH)["kekurangan"].to_numpy()
    km = 111.32
    x = (table["longitude"].to_numpy() - longitude) * km * np.cos(np.radians(latitude))
    y = (table["latitude"].to_numpy() - latitude) * km
    here = (abs(x) < PLAY_SIZE[0] / 2 - 3) & (abs(y) < PLAY_SIZE[1] / 2 - 3)
    spots = np.round(np.column_stack([x, y])[here], 1)
    weight = np.round(lack[here], 1)
    apart = np.linalg.norm(spots[:, None] - spots[None], axis=2)
    best = pick_sites(csr_matrix((apart <= REACH).astype(float)), weight, PIECES)
    assert best.gap < 1e-6, f"{name}: jawaban terbaik belum terbukti"

    # Kekurangan satu kode pos dibagi rata ke petak-petak di wilayahnya.
    half = np.array(PLAY_SIZE) / 2
    grid = honeycomb(-half, half, PLAY_HEX)
    away, owner = cKDTree(spots).query(grid)
    size = np.sqrt(table["land_km2"].to_numpy()[here] / np.pi)
    near = away < np.clip(size[owner] * 1.5, 3.2, 9)
    grid, owner = grid[near], owner[near]
    share = weight / np.maximum(np.bincount(owner, minlength=len(spots)), 1)
    cities = table["city"].to_numpy()[here]
    return {
        "nama": name,
        "total": round(float(weight.sum()), 1),
        "terbaik": round(float(best.covered), 1),
        "jawaban": [int(i) for i in best.chosen],
        "wilayah": [
            [*map(float, spot), float(w), str(city)]
            for spot, w, city in zip(spots, weight, cities, strict=True)
        ],
        "petak": [
            [round(float(a), 1), round(float(b), 1), round(float(share[i]), 2)]
            for (a, b), i in zip(grid, owner, strict=True)
        ],
    }


def challenges() -> dict:
    return {
        "bidak": PIECES,
        "jangkauan": REACH,
        "ukuran": PLAY_SIZE,
        "sisi": PLAY_HEX,
        "kota": [challenge(name, *spot) for name, spot in CITIES.items()],
    }
