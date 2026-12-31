"""Menggabungkan kebutuhan, stasiun yang ada, dan pemilihan lokasi menjadi satu rencana."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from .coverage import pick_sites
from .data import STATE_NAMES, areas, stations
from .demand import electric_cars, electric_share, features, model, neighbourhood
from .errors import SpkluError
from .geo import distance_km, nearest, within

GOALS = {
    "kekurangan": "Kekurangan colokan terbesar",
    "penduduk": "Penduduk yang belum terlayani",
    "cepat": "Penduduk tanpa pengisian cepat",
}
MAX_SITES = 200
RADIUS = (2, 50)
MAX_CUSTOM = 2_000


@dataclass(frozen=True)
class Settings:
    """Aturan satu rencana."""

    sites: int = 50
    radius_km: float = 10
    goal: str = "kekurangan"
    states: tuple[str, ...] = ()  # kosong berarti seluruh Amerika Serikat
    growth: float = 0.0  # kenaikan kebutuhan, 0.2 berarti 20%
    required: tuple[str, ...] = ()  # kode pos yang harus dibangun
    excluded: tuple[str, ...] = ()  # kode pos yang tidak boleh dipilih
    custom: tuple[tuple[str, float, float], ...] = field(default=())  # calon lokasi sendiri

    def __post_init__(self):
        if self.goal not in GOALS:
            raise SpkluError(f"Tujuan '{self.goal}' tidak dikenal. Pilih: {', '.join(GOALS)}.")
        if not 1 <= self.sites <= MAX_SITES:
            raise SpkluError(f"Jumlah lokasi harus antara 1 dan {MAX_SITES}.")
        if not RADIUS[0] <= self.radius_km <= RADIUS[1]:
            raise SpkluError(f"Jangkauan harus antara {RADIUS[0]} dan {RADIUS[1]} km.")
        if not 0 <= self.growth <= 5:
            raise SpkluError("Kenaikan kebutuhan harus antara 0 dan 500%.")
        if unknown := set(self.states) - set(STATE_NAMES):
            raise SpkluError(f"Negara bagian tidak dikenal: {', '.join(sorted(unknown))}.")
        if len(self.required) > self.sites:
            raise SpkluError("Lokasi yang wajib dibangun lebih banyak dari jumlah lokasi.")
        if both := set(self.required) & set(self.excluded):
            raise SpkluError(f"Kode pos {min(both)} diwajibkan sekaligus dikecualikan.")
        if len(self.custom) > MAX_CUSTOM:
            raise SpkluError(f"Calon lokasi paling banyak {MAX_CUSTOM}.")


@dataclass(frozen=True)
class Plan:
    settings: Settings
    sites: pd.DataFrame  # lokasi terpilih, urut dari yang sebaiknya dibangun lebih dulu
    inside: np.ndarray  # wilayah yang ikut dihitung
    covered: np.ndarray  # wilayah yang terjangkau, sebaris dengan areas()
    total: float  # seluruh nilai yang bisa dijangkau di wilayah yang dipilih
    reached: float
    gap: float  # jarak terjauh dari jawaban terbaik, 0 berarti terbukti terbaik
    simple: float  # nilai bila memilih kode pos bernilai tertinggi satu per satu
    busiest: float  # nilai bila memilih kode pos dengan stasiun terbanyak


@lru_cache(maxsize=1)
def base_table() -> pd.DataFrame:
    """Data wilayah ditambah perkiraan kebutuhan dan colokan umum yang sudah ada."""
    place = areas().copy()
    near = neighbourhood(place)
    electric = electric_share(place, electric_cars())
    public = stations()[stations()["public"]]
    ports = (public["level2"] + public["fast"]).groupby(public["zip"]).sum()
    place["need"] = model().predict(features(place, near, electric))
    place["ports"] = place["zip"].map(ports).fillna(0).to_numpy(float)
    place["station_count"] = place["zip"].map(public["zip"].value_counts()).fillna(0).astype(int)
    place["electric"] = electric
    return place.join(near)


@lru_cache(maxsize=8)
def supply(radius_km: float) -> pd.DataFrame:
    """Kebutuhan dan colokan dalam radius tertentu dari setiap wilayah."""
    table = base_table()
    points = table[["latitude", "longitude"]].to_numpy()
    near = within(points, points, radius_km)
    public = _public_ports(coarse=radius_km > 15)
    every = within(points, public[["latitude", "longitude"]].to_numpy(), radius_km)
    return pd.DataFrame(
        {
            "need_near": near @ table["need"].to_numpy(),
            "ports_near": every @ public["ports"].to_numpy(float),
            "fast_near": every @ public["fast"].to_numpy(float),
        },
        index=table.index,
    )


def _public_ports(coarse: bool) -> pd.DataFrame:
    """Colokan umum per titik. Untuk radius besar, stasiun dalam kotak 1 km digabung agar cepat."""
    public = stations()[stations()["public"]]
    ports = pd.DataFrame(
        {
            "latitude": public["latitude"].astype(float),
            "longitude": public["longitude"].astype(float),
            "ports": public["level2"] + public["fast"],
            "fast": public["fast"],
        }
    )
    if not coarse:
        return ports
    cell = [ports["latitude"].round(2), ports["longitude"].round(2)]
    return ports.groupby(cell).agg(
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
        ports=("ports", "sum"),
        fast=("fast", "sum"),
    )


def unmet(radius_km: float, growth: float = 0.0) -> pd.DataFrame:
    """Bagian kebutuhan yang belum terpenuhi di setiap wilayah.

    Pemenuhan dihitung bersama seluruh wilayah dalam jangkauan, karena orang juga mengisi daya di
    kode pos sebelah. Contoh: dalam 10 km wajar ada 100 colokan dan baru ada 60, maka 40% belum
    terpenuhi, dan kebutuhan setiap wilayah di sana dianggap kurang 40%.
    """
    around = supply(radius_km)
    need_near = around["need_near"] * (1 + growth)
    share = np.clip(1 - around["ports_near"] / np.maximum(need_near, 1e-9), 0, 1)
    table = base_table()
    return pd.DataFrame(
        {
            "share": share,
            "kekurangan": table["need"] * (1 + growth) * share,
            "penduduk": table["population"] * share,
            "cepat": table["population"] * (around["fast_near"] == 0),
        }
    )


def make_plan(settings: Settings, time_limit: float = 10.0) -> Plan:
    table = base_table()
    inside = np.ones(len(table), dtype=bool)
    if settings.states:
        inside = table["state"].isin(settings.states).to_numpy()
    weight = np.where(inside, unmet(settings.radius_km, settings.growth)[settings.goal], 0.0)
    if weight.sum() <= 0:
        raise SpkluError("Tidak ada kekurangan di wilayah ini. Coba tujuan atau jangkauan lain.")

    points = table[["latitude", "longitude"]].to_numpy()
    if settings.custom:
        names = [str(name) for name, _, _ in settings.custom]
        spots = np.array([[lat, lon] for _, lat, lon in settings.custom], dtype=float)
        candidates = pd.DataFrame({"zip": names, "latitude": spots[:, 0], "longitude": spots[:, 1]})
    else:
        candidates = table.loc[inside, ["zip", "latitude", "longitude"]].reset_index(drop=True)
    position = pd.Series(np.arange(len(candidates)), index=candidates["zip"])
    position = position[~position.index.duplicated()]
    for zips in (settings.required, settings.excluded):
        for code in zips:
            if code not in position.index:
                raise SpkluError(f"{code} tidak ada di antara calon lokasi.")

    cover = within(points, candidates[["latitude", "longitude"]].to_numpy(), settings.radius_km)
    if settings.custom:  # persentase dihitung dari yang memang bisa dijangkau calon lokasinya
        weight = np.where(cover.getnnz(axis=1) > 0, weight, 0.0)
    if settings.excluded:
        allowed = np.ones(len(candidates))
        allowed[position[list(settings.excluded)]] = 0
        cover = cover.multiply(allowed[None, :]).tocsr()
        cover.eliminate_zeros()
    required = position[list(settings.required)].to_numpy(int)
    choice = pick_sites(cover, weight, settings.sites, required, time_limit)

    kept = choice.chosen
    if choice.covered <= 0:
        raise SpkluError(
            "Colokan di sekitar semua calon lokasi sudah cukup. Coba tujuan, jangkauan, atau "
            "kenaikan kebutuhan yang lain."
        )
    covered = np.asarray(cover[:, kept].sum(axis=1)).ravel() > 0
    return Plan(
        settings=settings,
        sites=_describe(candidates.iloc[kept], choice.gains, weight.sum(), settings),
        inside=inside,
        covered=covered & inside,
        total=float(weight.sum()),
        reached=choice.covered,
        gap=choice.gap,
        simple=_naive(cover, weight, weight, candidates, table, settings),
        busiest=_naive(cover, weight, table["station_count"], candidates, table, settings),
    )


def _naive(cover, weight, rank, candidates, table, settings) -> float:
    """Pembanding: ambil calon bernilai tertinggi tanpa melihat tumpang tindih."""
    if settings.custom:
        _, index = nearest(candidates[["latitude", "longitude"]], table[["latitude", "longitude"]])
        value = np.asarray(rank, dtype=float)[index]
    else:
        value = pd.Series(np.asarray(rank, dtype=float), index=table["zip"])
        value = value.reindex(candidates["zip"]).to_numpy()
    best = np.argsort(-value, kind="stable")[: settings.sites]
    return float(weight[np.asarray(cover[:, best].sum(axis=1)).ravel() > 0].sum())


def _describe(chosen, gains, total, settings: Settings) -> pd.DataFrame:
    """Keterangan setiap lokasi terpilih untuk tabel, peta, dan unduhan."""
    table = base_table()
    points = table[["latitude", "longitude"]].to_numpy()
    spots = chosen[["latitude", "longitude"]].to_numpy()
    _, home = nearest(spots, points)
    near = within(spots, points, settings.radius_km)
    distance, _ = nearest(spots, _fast_points())
    need = (near @ table["need"].to_numpy()) * (1 + settings.growth)
    public = _public_ports(coarse=settings.radius_km > 15)
    around = within(spots, public[["latitude", "longitude"]].to_numpy(), settings.radius_km)
    ports = around @ public["ports"].to_numpy(float)
    return pd.DataFrame(
        {
            "order": np.arange(1, len(chosen) + 1),
            "zip": chosen["zip"].to_numpy(),
            "city": table["city"].to_numpy()[home],
            "state": table["state"].astype(str).to_numpy()[home],
            "latitude": spots[:, 0],
            "longitude": spots[:, 1],
            "gain": gains,
            "share": np.cumsum(gains) / total,
            "population": (near @ table["population"].to_numpy(float)).astype(int),
            "need": need,
            "ports": ports.astype(int),
            "fast_km": distance,
        }
    )


@lru_cache(maxsize=1)
def _fast_points() -> np.ndarray:
    public = stations()
    public = public[public["public"] & (public["fast"] > 0)]
    return public[["latitude", "longitude"]].to_numpy()


def find_area(code: str) -> pd.Series:
    """Satu baris wilayah menurut kode posnya."""
    table = base_table()
    code = str(code).strip()
    spot = int(table["zip"].searchsorted(code))
    if spot == len(table) or table["zip"].iat[spot] != code:
        raise SpkluError(
            f"Kode pos {code or '(kosong)'} tidak ditemukan. Isi lima angka, misalnya 90012."
        )
    return table.iloc[spot]


def area_at(latitude: float, longitude: float) -> pd.Series:
    """Wilayah yang titik tengahnya paling dekat dengan sebuah titik di peta."""
    distance, index = nearest([[latitude, longitude]], base_table()[["latitude", "longitude"]])
    if distance[0] > 80:
        raise SpkluError("Titik itu berada di luar wilayah Amerika Serikat.")
    return base_table().iloc[int(index[0])]


def nearby_stations(latitude: float, longitude: float, radius_km: float, limit: int = 50):
    """Stasiun umum terdekat beserta jaraknya."""
    public = stations()[stations()["public"]]
    distance = distance_km(latitude, longitude, public["latitude"], public["longitude"])
    found = public.assign(distance_km=distance)
    return found[found["distance_km"] <= radius_km].nsmallest(limit, "distance_km")


def similar_areas(code: str, limit: int = 5) -> pd.DataFrame:
    """Wilayah lain dengan ciri paling mirip, sebagai pembanding jumlah colokan."""
    table = base_table()
    area = find_area(code)
    traits = features(table, table[["population_near", "jobs_near"]], table["electric"].to_numpy())
    standard = (traits - traits.mean()) / traits.std()
    gap = ((standard - standard.loc[area.name]) ** 2).sum(axis=1).drop(area.name)
    return table.loc[gap.nsmallest(limit).index]
