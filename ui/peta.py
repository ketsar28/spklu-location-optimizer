"""Komponen peta. Python hanya mengirim data ringkas, gambarnya dibuat di peramban."""

import base64
import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from spklu.data import STATE_NAMES
from spklu.planning import Plan, unmet

from .komponen import component
from .tata_letak import angka

STATIC = Path(__file__).parent.parent / "static"

_MAP = component(
    "peta",
    html='<div class="peta"><div class="kanvas"></div><div class="kendali" hidden></div></div>',
    extra_css=(STATIC / "maplibre-gl.css").read_text(encoding="utf-8"),
)


@lru_cache(maxsize=1)
def _names() -> tuple[list[str], list[str]]:
    """Urutan jaringan dan negara bagian di static/stasiun.bin."""
    saved = json.loads((STATIC / "beranda.json").read_text(encoding="utf-8"))
    return saved["jaringan"], saved["negara"]


def network_names() -> list[str]:
    """Jaringan yang bisa disaring di peta, dari yang terbanyak."""
    return _names()[0]


def plan_map(plan: Plan, key: str) -> None:
    """Lokasi terpilih, jangkauannya, dan titik kekurangan di sekitarnya."""
    rules = plan.settings
    weight = unmet(rules.radius_km, rules.growth)[rules.goal].to_numpy()
    if rules.states:
        weight = np.where(plan.inside, weight, 0)
    top = np.quantile(weight[weight > 0], 0.995)
    small = np.ceil(255 * np.sqrt(np.clip(weight / top, 0, 1))).astype("u1")
    unit = "colokan" if rules.goal == "kekurangan" else "penduduk"
    sites = [
        {
            "order": int(row.order),
            "at": [round(row.longitude, 5), round(row.latitude, 5)],
            "share": round(row.share, 4),
            "title": f"{row.zip}, {row.city}, {row.state}",
            "lines": [
                f"Menjangkau {angka(row.gain)} {unit} yang belum terlayani",
                f"{angka(row.population)} penduduk dalam {angka(rules.radius_km)} km",
                f"Pengisian cepat terdekat {angka(row.fast_km, 1)} km",
            ],
        }
        for row in plan.sites.itertuples()
    ]
    _MAP(
        key=key,
        data={
            "mode": "rencana",
            "weight": base64.b64encode(small.tobytes()).decode(),
            "sites": sites,
            "radius": rules.radius_km,
        },
    )


def area_map(
    area: pd.Series, radius_km: float, near: pd.DataFrame, short: bool, on_pick: Callable, key: str
) -> None:
    """Satu wilayah dengan stasiun di sekitarnya. Klik peta memilih wilayah lain."""
    _MAP(
        key=key,
        data={
            "mode": "cek",
            "at": [float(area["longitude"]), float(area["latitude"])],
            "label": area["zip"],
            "radius": radius_km,
            "short": bool(short),
            "stations": [
                {
                    "at": [round(float(row.longitude), 5), round(float(row.latitude), 5)],
                    "title": row.name,
                    "fast": row.fast > 0,
                    "lines": [
                        f"{row.address}, {row.city}",
                        f"{row.network}, {row.level2 + row.fast} colokan"
                        + (f" ({row.fast} cepat)" if row.fast else ""),
                    ],
                }
                for row in near.itertuples(index=False)
            ],
        },
        on_picked_change=on_pick,
    )


def network_map(
    states: tuple[str, ...],
    networks: tuple[str, ...],
    kind: str,
    growth: pd.DataFrame,
    zones: pd.DataFrame | None,
    squeeze: float,
    key: str,
) -> None:
    """Semua stasiun umum dengan pemutar tahun, bisa diwarnai menurut zona."""
    known, state_order = _names()
    _MAP(
        key=key,
        data={
            "mode": "stasiun",
            "states": [state_order.index(code) for code in states],
            "networks": [known.index(name) for name in networks],
            "kind": kind,
            "zones": []
            if zones is None
            else zones[["latitude", "longitude"]].round(4).to_numpy().tolist(),
            "squeeze": squeeze,
            "totals": growth["total"].astype(int).tolist(),
            "networkNames": known,
            "stateNames": [STATE_NAMES[code] for code in state_order],
        },
    )
