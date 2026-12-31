"""Perkiraan kebutuhan colokan per kode pos.

Model regresi Poisson belajar dari ciri wilayah: penduduk, pekerja, usaha, pendidikan, hunian, dan
mobil listrik terdaftar. Jumlah stasiun yang sudah ada TIDAK ikut menjadi masukan. Hasilnya dibaca
sebagai "colokan yang wajar ada di wilayah seperti ini", lalu dibandingkan dengan yang sudah ada.
"""

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .data import FOLDER, about
from .errors import SpkluError
from .geo import within

NEIGHBOUR_KM = 10

# Ciri yang dijelaskan bersama di layar. Setiap kolom FEATURES masuk tepat satu kelompok.
GROUPS = {
    "Tempat kerja dan usaha": ("jobs", "businesses"),
    "Penduduk dan luas wilayah": ("population", "land"),
    "Pendidikan dan jenis hunian": ("degree", "apartment"),
    "Mobil listrik di negara bagian": ("electric",),
    "Keramaian di sekitarnya": ("jobs_near", "population_near"),
}
FEATURES = tuple(name for names in GROUPS.values() for name in names)


def neighbourhood(areas: pd.DataFrame) -> pd.DataFrame:
    """Jumlah penduduk dan pekerja dalam radius 10 km dari titik tengah setiap wilayah."""
    points = areas[["latitude", "longitude"]].to_numpy()
    near = within(points, points, NEIGHBOUR_KM)
    return pd.DataFrame(
        {
            "population_near": near @ areas["population"].to_numpy(float),
            "jobs_near": near @ areas["jobs"].to_numpy(float),
        },
        index=areas.index,
    )


def electric_share(areas: pd.DataFrame, cars: dict[str, int]) -> np.ndarray:
    """Mobil listrik terdaftar per penduduk di negara bagian setiap wilayah."""
    state = areas["state"].astype(str)
    people = areas.groupby(state)["population"].sum()
    return state.map(cars).to_numpy(float) / state.map(people).to_numpy(float)


def features(areas: pd.DataFrame, near: pd.DataFrame, electric: np.ndarray) -> pd.DataFrame:
    """Menyusun masukan model. Nilai kosong diganti nilai tengah nasional."""
    return pd.DataFrame(
        {
            "jobs": np.log1p(areas["jobs"].astype(float)),
            "businesses": np.log1p(areas["businesses"].astype(float)),
            "population": np.log1p(areas["population"].astype(float)),
            "land": np.log1p(areas["land_km2"].astype(float)),
            "degree": areas["degree_share"].astype(float).fillna(0.23),
            "apartment": areas["apartment_share"].astype(float).fillna(0.01),
            "electric": np.log(np.maximum(electric, 1e-5)),
            "jobs_near": np.log1p(near["jobs_near"].astype(float)),
            "population_near": np.log1p(near["population_near"].astype(float)),
        },
        index=areas.index,
    )[list(FEATURES)]


@dataclass(frozen=True)
class DemandModel:
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    base: float
    report: dict

    @classmethod
    def load(cls) -> "DemandModel":
        saved = json.loads((FOLDER / "model.json").read_text(encoding="utf-8"))
        if tuple(saved["masukan"]) != FEATURES:
            raise RuntimeError(
                "model.json tidak cocok dengan kode. Jalankan scripts/latih_model.py"
            )
        arrays = (np.array(saved[key]) for key in ("rata", "sebaran", "bobot"))
        return cls(*arrays, saved["dasar"], saved["laporan"])

    def parts(self, inputs: pd.DataFrame) -> np.ndarray:
        return (inputs.to_numpy(float) - self.mean) / self.scale * self.weight

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Colokan yang wajar ada."""
        return np.exp(self.base + self.parts(inputs).sum(axis=1))

    def explain(self, inputs: pd.DataFrame) -> dict[str, float]:
        """Pengali setiap kelompok ciri dibanding wilayah rata-rata. 2 berarti dua kali lipat."""
        part = dict(zip(FEATURES, self.parts(inputs)[0], strict=True))
        return {
            label: float(np.exp(sum(part[name] for name in names)))
            for label, names in GROUPS.items()
        }


@lru_cache(maxsize=1)
def model() -> DemandModel:
    return DemandModel.load()


LIMITS = {
    "population": (0, 200_000),
    "jobs": (0, 300_000),
    "businesses": (0, 10_000),
    "degree_share": (0, 1),
    "apartment_share": (0, 1),
}


def what_if(area: pd.Series, near: pd.Series, electric: float, **changes: float) -> dict:
    """Menghitung ulang satu wilayah dengan ciri yang diubah."""
    row = area.copy()
    around = near.copy()
    for name, value in changes.items():
        if name == "electric_growth":
            if not 0 <= value <= 10:
                raise SpkluError("Kenaikan mobil listrik harus antara 0 dan 1000%.")
            electric *= 1 + value
            continue
        if name not in LIMITS:
            raise SpkluError(f"Ciri '{name}' tidak dikenal.")
        low, high = LIMITS[name]
        if not low <= value <= high:
            raise SpkluError(f"Nilai {name} harus antara {low} dan {high}.")
        if name in ("population", "jobs"):  # wilayah ini ikut terhitung dalam sekitarnya
            around[f"{name}_near"] = max(0.0, around[f"{name}_near"] + value - row[name])
        row[name] = value
    inputs = features(row.to_frame().T, around.to_frame().T, np.array([electric]))
    return {"need": float(model().predict(inputs)[0]), "factors": model().explain(inputs)}


def electric_cars() -> dict[str, int]:
    return about()["mobil_listrik"]
