"""Pembacaan daftar calon lokasi milik pengguna dari CSV atau tempelan tabel."""

import csv
import io
import unicodedata

import pandas as pd

from .errors import SpkluError
from .planning import MAX_CUSTOM

NAME = ("nama", "name", "lokasi", "location", "alamat", "address", "id", "zip")
LAT = ("latitude", "lat", "lintang", "y")
LON = ("longitude", "lon", "lng", "long", "bujur", "x")
MAX_TEXT = 200_000
EXAMPLE = """nama,latitude,longitude
Presidio San Francisco,37.7989,-122.4662
Balai Kota Oakland,37.8053,-122.2726
Stasiun Ontario,34.0633,-117.6509
Pusat Kota Fresno,36.7378,-119.7871
"""


def _number(text: str, row: int, label: str) -> float:
    text = (text or "").strip()
    if text.count(",") == 1 and "." not in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        raise SpkluError(f"Baris {row}: {label} '{text[:30]}' bukan angka.") from None


def _clean(text: str) -> str:
    """Nama tanpa baris baru dan huruf tak terlihat, yang bisa dipakai menyamarkan isinya."""
    shown = (" " if unicodedata.category(c) in ("Cc", "Zl", "Zp") else c for c in text)
    return " ".join("".join(c for c in shown if unicodedata.category(c) != "Cf").split())


def read_candidates(text: str) -> pd.DataFrame:
    """Mengembalikan kolom name, latitude, longitude. Kesalahan menyebut nomor barisnya."""
    text = text.lstrip("\ufeff").strip()
    if not text:
        raise SpkluError("Berkasnya kosong.")
    if len(text) > MAX_TEXT:
        raise SpkluError("Berkas terlalu besar. Batasnya 200 KB.")
    first = text.splitlines()[0]
    separator = max(("\t", ";", ","), key=first.count)
    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=separator))
    except csv.Error:
        raise SpkluError("Susunan berkasnya rusak. Simpan ulang sebagai CSV.") from None
    header = [cell.strip().lower() for cell in rows[0]]

    def find(names):
        return next((header.index(name) for name in names if name in header), None)

    lat, lon, name = find(LAT), find(LON), find(NAME)
    if lat is None or lon is None:
        raise SpkluError("Kolom latitude dan longitude tidak ditemukan di baris pertama.")

    found, used = [], set()
    for number, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue
        if len(row) <= max(lat, lon):
            raise SpkluError(f"Baris {number}: kolomnya kurang.")
        y, x = _number(row[lat], number, "latitude"), _number(row[lon], number, "longitude")
        if not (17 <= y <= 72 and -180 <= x <= -64):
            raise SpkluError(
                f"Baris {number}: titiknya di luar Amerika Serikat. "
                "Latitude dan longitude mungkin tertukar."
            )
        label = _clean(row[name]) if name is not None and name < len(row) else ""
        label = base = (label or f"Lokasi {len(found) + 1}")[:80]
        copy = 2
        while label in used:
            label, copy = f"{base} ({copy})", copy + 1
        used.add(label)
        found.append((label, y, x))
        if len(found) > MAX_CUSTOM:
            raise SpkluError(f"Calon lokasi paling banyak {MAX_CUSTOM}.")
    if not found:
        raise SpkluError("Belum ada baris data di bawah judul kolom.")
    return pd.DataFrame(found, columns=["name", "latitude", "longitude"])
