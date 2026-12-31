"""Menyiapkan berkas ringkas untuk peramban di folder static/.

    python scripts/buat_data_peta.py

Jalankan setiap kali data atau model berubah, supaya peta dan Beranda ikut baru.
- wilayah.bin: letak setiap kode pos, urutannya sama dengan data/wilayah.parquet
- stasiun.bin: letak, tahun, negara bagian, jaringan, dan jenis setiap stasiun umum
- beranda.bin dan beranda.json: peta 3D, rencana contoh, dan pembandingnya
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile

from spklu import planning
from spklu.data import STATE_NAMES, about, areas, stations
from spklu.geo import within
from spklu.network import FIRST_YEAR, open_year
from spklu.planning import Settings, make_plan

ROOT = Path(__file__).parent.parent
STATIC = ROOT / "static"
LON, LAT = (-180.0, 120.0), (15.0, 60.0)  # awal dan rentang, dipakai juga di ui/komponen/peta.js
UNIT = 20_000
SITES, CURVE = 50, 200
MAX_NETWORKS = 80


def squeeze(points: pd.DataFrame) -> np.ndarray:
    """Koordinat menjadi bilangan 16 bit. Ketelitiannya sekitar 150 meter."""
    lon = (points["longitude"].to_numpy(float) - LON[0]) / LON[1]
    lat = (points["latitude"].to_numpy(float) - LAT[0]) / LAT[1]
    return np.round(np.column_stack([lon, lat]) * 65535).astype("<u2")


def cone(lat, lon, first, second, middle_lat, middle_lon) -> np.ndarray:
    """Proyeksi Albers, luas setiap wilayah tetap sebanding."""
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    first, second = np.radians(first), np.radians(second)
    n = (np.sin(first) + np.sin(second)) / 2
    c = np.cos(first) ** 2 + 2 * n * np.sin(first)
    far = np.sqrt(c - 2 * n * np.sin(np.radians(middle_lat))) / n
    rho = np.sqrt(np.maximum(c - 2 * n * np.sin(lat), 0)) / n
    turn = n * ((lon - np.radians(middle_lon) + np.pi) % (2 * np.pi) - np.pi)
    return np.column_stack([rho * np.sin(turn), far - rho * np.cos(turn)])


def flat(lat, lon, state) -> np.ndarray:
    """Peta Amerika Serikat dengan Alaska dan Hawaii dipindah ke kiri bawah."""
    state = np.asarray(state, dtype=str)
    place = cone(lat, lon, 29.5, 45.5, 38, -96) * 4.2
    for name, args, size, shift in (
        ("AK", (55, 65, 64, -152), 0.95, (-1.36, -0.78)),
        ("HI", (8, 18, 20.6, -157.3), 4.2, (-0.8, -0.86)),
    ):
        here = state == name
        if here.any():
            moved = cone(np.asarray(lat)[here], np.asarray(lon)[here], *args) * size
            place[here] = moved + np.array(shift)
    return place


def outlines() -> np.ndarray:
    """Garis batas negara bagian sebagai pasangan titik."""
    lines = []
    with zipfile.ZipFile(ROOT / "data-mentah" / "batas.zip") as archive:
        parts = {name[-3:]: io.BytesIO(archive.read(name)) for name in archive.namelist()}
        reader = shapefile.Reader(shp=parts["shp"], shx=parts["shx"], dbf=parts["dbf"])
        for item in reader.iterShapeRecords():
            code = item.record["STUSPS"]
            if code not in STATE_NAMES:
                continue
            points = np.array(item.shape.points)
            for start, end in zip(item.shape.parts, [*item.shape.parts[1:], None], strict=True):
                ring = flat(
                    points[start:end, 1], points[start:end, 0], [code] * len(points[start:end])
                )
                keep = [0]
                for i in range(1, len(ring)):  # belokan yang tidak terlihat dibuang
                    if np.hypot(*(ring[i] - ring[keep[-1]])) > 0.006 or i == len(ring) - 1:
                        keep.append(i)
                ring = ring[keep]
                pairs = np.column_stack([ring[:-1], ring[1:]])
                # Alaska melewati garis tanggal, sehingga satu ruasnya melintasi seluruh peta.
                pairs = pairs[np.hypot(*(pairs[:, 2:] - pairs[:, :2]).T) < 0.5]
                if len(ring) > 3:
                    lines.append(pairs)
    return np.concatenate(lines)


def main() -> None:
    place, points = areas(), stations()[stations()["public"]].reset_index(drop=True)
    squeeze(place).tofile(STATIC / "wilayah.bin")

    networks = points["network"].astype(str).value_counts().index[:MAX_NETWORKS].tolist()
    states = list(STATE_NAMES)
    year = open_year(points)
    small = np.column_stack(
        [
            year - FIRST_YEAR,
            points["state"].astype(str).map(states.index),
            points["network"].astype(str).map({n: i for i, n in enumerate(networks)}).fillna(255),
            points["fast"] > 0,
        ]
    ).astype("u1")
    np.concatenate([squeeze(points).view("u1").reshape(-1, 4), small], axis=1).tofile(
        STATIC / "stasiun.bin"
    )

    # Beranda: stasiun digabung per kotak kecil dan tahun supaya ringan di HP.
    spot = flat(points["latitude"], points["longitude"], points["state"])
    cells = pd.DataFrame({"x": spot[:, 0], "y": spot[:, 1], "year": year, "count": 1})
    box = [cells["x"].round(2), cells["y"].round(2), cells["year"]]
    cells = cells.groupby(box).agg({"x": "mean", "y": "mean", "year": "first", "count": "sum"})
    cells = cells.reset_index(drop=True).sort_values("year")
    lights = np.column_stack(
        [cells["x"] * UNIT, cells["y"] * UNIT, cells["year"] - FIRST_YEAR, cells["count"]]
    )

    table = planning.base_table()
    lack = planning.unmet(10)["kekurangan"].to_numpy()
    where = flat(table["latitude"], table["longitude"], table["state"])
    grid = pd.DataFrame({"x": where[:, 0], "y": where[:, 1], "v": lack})
    grid = grid[grid["v"] > 0].groupby([grid["x"].round(2), grid["y"].round(2)])
    grid = grid.agg({"x": "mean", "y": "mean", "v": "sum"})
    grid = grid[grid["v"] > 2]
    towers = np.column_stack(
        [grid["x"] * UNIT, grid["y"] * UNIT, np.minimum(grid["v"] * 20, 32000)]
    )

    lines = outlines() * UNIT
    parts = [np.round(part).astype("<i2") for part in (lines, lights, towers)]
    np.concatenate([part.ravel() for part in parts]).tofile(STATIC / "beranda.bin")

    plan = make_plan(Settings(sites=SITES), time_limit=60)
    # Hasil terbaik dihitung untuk beberapa jumlah lokasi, sisanya ditarik garis lurus.
    best = {0: 0.0, SITES: plan.reached / plan.total}
    for sites in (1, 3, 10, 25, 100, CURVE):
        found = make_plan(Settings(sites=sites), time_limit=15)
        best[sites] = found.reached / found.total
    counts = sorted(best)
    curve = np.interp(np.arange(1, CURVE + 1), counts, [best[count] for count in counts])
    sites = plan.sites
    xy = flat(sites["latitude"], sites["longitude"], sites["state"])

    points_all = table[["latitude", "longitude"]].to_numpy()
    busiest = np.argsort(-table["station_count"].to_numpy(), kind="stable")[:CURVE]
    cover = within(points_all, points_all[busiest], 10).toarray() > 0
    seen = np.maximum.accumulate(cover, axis=1)
    old = (lack[:, None] * seen).sum(axis=0) / lack.sum()

    count = year.value_counts().sort_index().cumsum()
    crowd = table["station_count"].sort_values(ascending=False).cumsum()
    saved = {
        "separuh": round(float((crowd < crowd.iloc[-1] / 2).mean()), 4),
        "tanggal": about()["diambil"],
        "bagian": [part.shape[0] for part in parts],
        "tahun": [int(count.get(y, 0)) for y in range(FIRST_YEAR, int(year.max()) + 1)],
        "stasiun": len(points),
        "wilayah": len(table),
        "kekurangan": round(float(lack.sum())),
        "kebutuhan": round(float(table["need"].sum())),
        "lokasi": [
            [
                round(float(x), 3),
                round(float(y), 3),
                row.city,
                row.state,
                round(float(row.share), 4),
            ]
            for (x, y), row in zip(xy, sites.itertuples(), strict=True)
        ],
        "terjangkau": round(plan.reached / plan.total, 4),
        "kurva": curve.round(4).tolist(),
        "ramai": old.round(4).tolist(),
        "jaringan": networks,
        "negara": states,
    }
    (STATIC / "beranda.json").write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    print({key: saved[key] for key in ("bagian", "separuh", "stasiun", "kekurangan", "terjangkau")})
    print("kurva", saved["kurva"][9::40], "ramai", saved["ramai"][9::40], "celah", plan.gap)
    print({f.name: f.stat().st_size for f in STATIC.glob("*.bin")})


if __name__ == "__main__":
    main()
