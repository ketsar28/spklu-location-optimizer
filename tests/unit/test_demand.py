import numpy as np
import pytest

from spklu import planning
from spklu.demand import FEATURES, GROUPS, model, what_if
from spklu.errors import SpkluError

NEAR = ["population_near", "jobs_near"]


@pytest.fixture(scope="module")
def downtown():
    return planning.find_area("90012")


def change(area, **changes):
    return what_if(area, area[NEAR], area["electric"], **changes)


def test_jumlah_stasiun_bukan_masukan_model():
    # Model lama memakai jumlah charger untuk menebak jumlah stasiun, jadi jawabannya bocor.
    assert not {"ports", "station_count", "level2", "fast"} & set(FEATURES)
    assert sorted(FEATURES) == sorted(name for names in GROUPS.values() for name in names)


def test_model_lebih_baik_dari_sekadar_jumlah_penduduk():
    report = model().report
    assert report["model"]["dijelaskan"] > 0.7
    assert report["model"]["dijelaskan"] > report["sebanding_penduduk"]["dijelaskan"] + 0.2


def test_jumlah_perkiraan_sama_dengan_kenyataan():
    table = planning.base_table()
    assert table["need"].sum() == pytest.approx(table["ports"].sum(), rel=0.02)
    assert np.isfinite(table["need"]).all() and (table["need"] > 0).all()


def test_tanpa_perubahan_hasilnya_tetap(downtown):
    assert change(downtown)["need"] == pytest.approx(downtown["need"])


def test_pengali_kelompok_membentuk_hasilnya(downtown):
    result = change(downtown)
    assert np.exp(model().base) * np.prod(list(result["factors"].values())) == pytest.approx(
        result["need"]
    )


@pytest.mark.parametrize("name", ["population", "jobs", "businesses"])
def test_wilayah_lebih_ramai_butuh_lebih_banyak(downtown, name):
    assert change(downtown, **{name: downtown[name] * 1.5})["need"] > downtown["need"]


def test_mobil_listrik_bertambah_kebutuhan_naik(downtown):
    assert change(downtown, electric_growth=0.5)["need"] > downtown["need"]


@pytest.mark.parametrize("wrong", [{"population": -1}, {"degree_share": 2}, {"tinggi": 1}])
def test_perubahan_mustahil_ditolak(downtown, wrong):
    with pytest.raises(SpkluError):
        change(downtown, **wrong)
