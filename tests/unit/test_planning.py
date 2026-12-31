import json

import numpy as np
import pandas as pd
import pytest

from spklu import planning
from spklu.errors import SpkluError
from spklu.export import table, to_csv, to_geojson
from spklu.geo import distance_km
from spklu.planning import Settings, make_plan


@pytest.fixture(scope="module")
def plan():
    return make_plan(Settings(sites=12, states=("NV",)))


def test_lokasi_berada_di_negara_bagian_yang_dipilih(plan):
    assert len(plan.sites) == 12
    assert set(plan.sites["state"]) == {"NV"}
    assert plan.sites["zip"].is_unique


def test_yang_terjangkau_benar_benar_dalam_radius(plan):
    points = planning.base_table().loc[plan.covered, ["latitude", "longitude"]]
    gaps = [
        distance_km(row.latitude, row.longitude, plan.sites["latitude"], plan.sites["longitude"])
        for row in points.itertuples()
    ]
    assert max(gap.min() for gap in gaps) <= 10


def test_nilai_dihitung_ulang_dari_wilayah(plan):
    weight = planning.unmet(10)["kekurangan"].to_numpy()
    assert weight[plan.covered].sum() == pytest.approx(plan.reached)
    assert plan.sites["gain"].sum() == pytest.approx(plan.reached)
    assert plan.reached <= plan.total


def test_mengalahkan_cara_sederhana(plan):
    assert plan.reached >= plan.simple
    assert plan.reached >= plan.busiest
    assert plan.gap < 0.01


def test_kekurangan_tidak_pernah_negatif_dan_nol_saat_cukup():
    around, lack = planning.supply(10), planning.unmet(10)
    assert lack["share"].between(0, 1).all()
    assert (lack.loc[around["ports_near"] >= around["need_near"], "kekurangan"] == 0).all()


def test_kebutuhan_naik_kekurangan_ikut_naik():
    assert planning.unmet(10, 0.5)["kekurangan"].sum() > planning.unmet(10)["kekurangan"].sum()


def test_wajib_dan_dikecualikan(plan):
    first, second = plan.sites["zip"].iloc[:2]
    other = make_plan(Settings(sites=3, states=("NV",), required=("89049",), excluded=(first,)))
    assert other.sites["zip"].iloc[0] == "89049"
    assert first not in set(other.sites["zip"])
    assert second


def test_calon_lokasi_sendiri():
    spots = (("Gudang A", 37.80, -122.43), ("Gudang B", 41.90, -87.68), ("Gurun", 37.5, -116.5))
    plan = make_plan(Settings(sites=2, custom=spots, goal="penduduk"))
    assert set(plan.sites["zip"]) == {"Gudang A", "Gudang B"}


def test_calon_lokasi_yang_sudah_cukup_diberi_penjelasan():
    with pytest.raises(SpkluError, match="sudah cukup"):
        make_plan(Settings(sites=1, custom=(("Pusat Los Angeles", 34.05, -118.24),)))


@pytest.mark.parametrize("goal", planning.GOALS)
def test_semua_tujuan_menghasilkan_rencana(goal):
    assert make_plan(Settings(sites=3, states=("VT",), goal=goal)).reached > 0


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"sites": 0}, "Jumlah lokasi"),
        ({"radius_km": 1}, "Jangkauan"),
        ({"goal": "untung"}, "Tujuan"),
        ({"states": ("XX",)}, "XX"),
        ({"sites": 1, "required": ("90012", "90013")}, "wajib"),
        ({"required": ("90012",), "excluded": ("90012",)}, "90012"),
    ],
)
def test_aturan_mustahil_ditolak(wrong, message):
    with pytest.raises(SpkluError, match=message):
        Settings(**wrong)


def test_kode_pos_tidak_dikenal():
    with pytest.raises(SpkluError, match="tidak ditemukan"):
        planning.find_area("00000")
    with pytest.raises(SpkluError, match="calon lokasi"):
        make_plan(Settings(sites=2, states=("NV",), required=("90012",)))


def test_klik_peta_menemukan_wilayah_terdekat():
    assert planning.area_at(34.06, -118.24)["zip"] == "90012"
    with pytest.raises(SpkluError, match="di luar"):
        planning.area_at(0, 0)


def test_stasiun_terdekat_terurut():
    found = planning.nearby_stations(34.05, -118.24, 3, limit=10)
    assert len(found) == 10
    assert found["distance_km"].is_monotonic_increasing and found["distance_km"].max() <= 3


def test_wilayah_mirip_bukan_dirinya_sendiri():
    similar = planning.similar_areas("90012")
    assert len(similar) == 5 and "90012" not in set(similar["zip"])


def test_unduhan_csv_dan_geojson(plan):
    lines = to_csv(plan).splitlines()
    assert len(lines) == 13 and lines[0].startswith("urutan,lokasi,kota")
    shapes = json.loads(to_geojson(plan))["features"]
    longitude, latitude = shapes[0]["geometry"]["coordinates"]
    assert longitude < 0 < latitude


def test_nama_berisi_rumus_diamankan_di_csv():
    plan = make_plan(Settings(sites=1, custom=(("=SUM(A1)", 41.90, -87.68),)))
    assert ",'=SUM(A1)," in to_csv(plan)


def test_tabel_tanpa_nilai_kosong(plan):
    assert not table(plan).isna().any().any()
    assert isinstance(table(plan), pd.DataFrame) and np.isfinite(plan.gap)
