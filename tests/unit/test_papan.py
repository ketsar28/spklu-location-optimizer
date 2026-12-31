"""Data papan Beranda dan tantangan lima lokasi."""

import json
from math import hypot
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "static"
HOME = json.loads((STATIC / "beranda.json").read_text(encoding="utf-8"))
GAME = json.loads((STATIC / "tantangan.json").read_text(encoding="utf-8"))


def test_petak_memuat_semua_stasiun_dan_kekurangan():
    opened = sum(tile[5][-1] for tile in HOME["petak"] if tile[5])
    assert opened == HOME["stasiun"]
    assert sum(tile[3] for tile in HOME["petak"]) == pytest.approx(HOME["kekurangan"], rel=0.01)
    assert sum(tile[4] for tile in HOME["petak"]) == 50


def test_jumlah_petak_di_tulisan_beranda_benar():
    page = STATIC.parent / "ui" / "komponen" / "beranda.html"
    shown = f"{len(HOME['petak']):,}".replace(",", ".")
    assert f"{shown} petak" in page.read_text(encoding="utf-8")


@pytest.mark.parametrize("city", GAME["kota"], ids=lambda city: city["nama"])
def test_jawaban_terbaik_bernilai_seperti_yang_ditulis(city):
    spots = city["wilayah"]
    chosen = [spots[i] for i in city["jawaban"]]
    assert len(chosen) == GAME["bidak"]
    reached = sum(
        weight
        for x, y, weight, _ in spots
        if any(hypot(x - a, y - b) <= GAME["jangkauan"] + 1e-6 for a, b, *_ in chosen)
    )
    assert reached == pytest.approx(city["terbaik"], abs=0.2)
    assert sum(tile[2] for tile in city["petak"]) <= city["total"] * 1.02
