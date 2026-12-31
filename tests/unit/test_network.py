import numpy as np
import pytest

from spklu import network
from spklu.bigquery import summary
from spklu.data import stations
from spklu.errors import SpkluError


def test_saringan_digabung():
    points = network.pick(states=("CA",), networks=("Tesla",), kind="cepat")
    assert len(points) and set(points["state"]) == {"CA"}
    assert set(points["network"]) == {"Tesla"} and (points["fast"] > 0).all()


def test_cepat_dan_biasa_membentuk_keseluruhan():
    every = network.pick()
    assert len(network.pick(kind="cepat")) + len(network.pick(kind="biasa")) == len(every)


def test_pertumbuhan_berjumlah_sama():
    points = stations()
    table = network.growth(points)
    assert table["total"].iloc[-1] == points["opened"].notna().sum()
    assert np.array_equal(table["added"].cumsum(), table["total"])


def test_zona_memuat_semua_stasiun_dari_barat_ke_timur():
    points = network.pick(states=("CA", "NY", "FL"))
    label, table = network.zones(points, 4)
    assert len(label) == len(points) and table["stations"].sum() == len(points)
    assert table["longitude"].is_monotonic_increasing


def test_zona_yang_mustahil_ditolak():
    with pytest.raises(SpkluError):
        network.zones(network.pick(), 1)
    with pytest.raises(SpkluError):
        network.zones(network.pick().head(2), 5)


def test_sisa_kelompok_digabung():
    counts = network.share_by(stations(), "network", limit=3)
    assert counts.index[-1] == "Lainnya" and counts.sum() == len(stations())


class FakeClient:
    def __init__(self, rows):
        self.rows = rows

    def query(self, text):
        assert "COUNT(*)" in text and "LIMIT" not in text
        return self

    def result(self, timeout):
        if self.rows is None:
            raise TimeoutError
        return self.rows


def test_bigquery_diringkas_dan_gagal_dengan_pesan_jelas():
    rows = [{"state": "CA", "fuel_type": "ELEC", "stations": 7}]
    assert summary({}, client=FakeClient(rows))["stations"].sum() == 7
    with pytest.raises(SpkluError, match="BigQuery tidak menjawab"):
        summary({}, client=FakeClient(None))
    with pytest.raises(SpkluError, match="Nama tabel"):
        summary({}, table="a; DROP TABLE b", client=FakeClient(rows))
