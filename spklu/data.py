"""Pembacaan data di folder data/. Penjelasan kolomnya ada di docs/konteks/pengetahuan.md."""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).parent.parent / "data"

STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "Washington DC",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia",
    "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}  # fmt: skip


@lru_cache(maxsize=1)
def areas() -> pd.DataFrame:
    """Satu baris per kode pos, terurut. Jangan diubah di tempat, buat salinannya."""
    return pd.read_parquet(FOLDER / "wilayah.parquet")


@lru_cache(maxsize=1)
def stations() -> pd.DataFrame:
    """Satu baris per stasiun yang beroperasi. Jangan diubah di tempat, buat salinannya."""
    return pd.read_parquet(FOLDER / "stasiun.parquet")


@lru_cache(maxsize=1)
def about() -> dict:
    """Tanggal data, jumlah baris, dan mobil listrik terdaftar per negara bagian."""
    return json.loads((FOLDER / "keterangan.json").read_text(encoding="utf-8"))
