"""Ringkasan stasiun yang sudah ada: penyaringan, pertumbuhan, dan pembagian zona."""

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

from .data import about, stations
from .errors import SpkluError

FIRST_YEAR = 2010
KINDS = ("semua", "cepat", "biasa")
MAX_ZONES = 8


def pick(
    states: tuple[str, ...] = (),
    networks: tuple[str, ...] = (),
    kind: str = "semua",
    public_only: bool = True,
) -> pd.DataFrame:
    """Stasiun menurut saringan. Urutan barisnya sama dengan data asalnya."""
    if kind not in KINDS:
        raise SpkluError(f"Jenis '{kind}' tidak dikenal. Pilih: {', '.join(KINDS)}.")
    points = stations()
    keep = np.ones(len(points), dtype=bool)
    if public_only:
        keep &= points["public"].to_numpy()
    if states:
        keep &= points["state"].isin(states).to_numpy()
    if networks:
        keep &= points["network"].isin(networks).to_numpy()
    if kind != "semua":
        fast = points["fast"].to_numpy() > 0
        keep &= fast if kind == "cepat" else ~fast
    return points[keep]


def open_year(points: pd.DataFrame) -> pd.Series:
    """Tahun buka. Yang lebih lama atau tidak tercatat masuk tahun pertama.

    Beberapa stasiun ditulis dengan tanggal buka yang belum tiba, jadi dibatasi tahun datanya.
    """
    year = points["opened"].dt.year.fillna(FIRST_YEAR).astype(int)
    return year.clip(FIRST_YEAR, int(about()["diambil"][:4]))


def growth(points: pd.DataFrame) -> pd.DataFrame:
    """Jumlah stasiun baru dan jumlah berjalan per tahun buka."""
    year = open_year(points)
    if year.empty:
        return pd.DataFrame({"year": [], "added": [], "total": []})
    years = np.arange(FIRST_YEAR, int(about()["diambil"][:4]) + 1)
    added = year.value_counts().reindex(years, fill_value=0).to_numpy()
    return pd.DataFrame({"year": years, "added": added, "total": added.cumsum()})


def zones(points: pd.DataFrame, count: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Membagi stasiun menjadi beberapa zona menurut letaknya dengan k-means.

    Bujur dikalikan kosinus lintang supaya satu satuan sama jauhnya ke segala arah.
    """
    if not 2 <= count <= MAX_ZONES:
        raise SpkluError(f"Jumlah zona harus antara 2 dan {MAX_ZONES}.")
    if len(points) < count:
        raise SpkluError("Stasiun yang tersaring lebih sedikit dari jumlah zona.")
    lat = points["latitude"].to_numpy(float)
    lon = points["longitude"].to_numpy(float)
    flat = np.column_stack([lat, lon * np.cos(np.radians(lat.mean()))])
    _, label = kmeans2(flat, count, iter=30, minit="++", seed=7)
    # Nomor zona diurutkan dari barat ke timur supaya tidak berubah-ubah.
    used = np.unique(label)
    middle = np.array([lon[label == zone].mean() for zone in used])
    rank = np.empty(count, dtype=int)
    rank[used[np.argsort(middle)]] = np.arange(len(used))
    label = rank[label]

    table = points.assign(zone=label, ports=points["level2"] + points["fast"])
    grouped = table.groupby("zone")
    recent = table[table["opened"] >= table["opened"].max() - pd.DateOffset(years=1)]
    summary = pd.DataFrame(
        {
            "latitude": grouped["latitude"].mean(),
            "longitude": grouped["longitude"].mean(),
            "stations": grouped.size(),
            "ports": grouped["ports"].sum(),
            "fast": grouped["fast"].sum(),
            "states": grouped["state"].agg(
                lambda s: ", ".join(s.astype(str).value_counts().index[:3])
            ),
            "network": grouped["network"].agg(lambda s: str(s.astype(str).mode().iloc[0])),
            "recent": recent.groupby("zone").size(),
        }
    )
    summary["recent"] = summary["recent"].fillna(0).astype(int)
    return label, summary.reset_index()


def share_by(points: pd.DataFrame, column: str, limit: int = 8) -> pd.Series:
    """Jumlah stasiun per jaringan atau tempat. Sisanya digabung menjadi satu."""
    counts = points[column].astype(str).replace("", "Tidak dicatat").value_counts()
    rest = counts.iloc[limit:].sum()
    counts = counts.iloc[:limit]
    return pd.concat([counts, pd.Series({"Lainnya": rest})]) if rest else counts
