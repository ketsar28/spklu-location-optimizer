import pytest

from spklu.candidates import EXAMPLE, read_candidates
from spklu.errors import SpkluError


def test_contoh_bisa_dibaca():
    assert len(read_candidates(EXAMPLE)) == 4


def test_tempelan_excel_dengan_koma_desimal():
    found = read_candidates("Lokasi\tLat\tLon\nGudang\t34,05\t-118,24\n")
    assert found.iloc[0].tolist() == ["Gudang", 34.05, -118.24]


def test_nama_kosong_dan_kembar_dibedakan():
    found = read_candidates("nama,lat,lon\n,34,-118\nA,34,-118\nA,35,-118\n")
    assert found["name"].tolist() == ["Lokasi 1", "A", "A (2)"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "kosong"),
        ("nama,alamat\nA,B", "latitude dan longitude"),
        ("nama,lat,lon", "Belum ada baris"),
        ("nama,lat,lon\nA,abc,-118", "Baris 2"),
        ("nama,lat,lon\nA,34,-118\nB,-118,34", "Baris 3"),
        ("nama,lat,lon\nA,34", "Baris 2"),
        ("nama,lat,lon\nA,nan,-118", "Baris 2"),
        ("nama,lat,lon\n" + "A" * 150_000 + ",34,-118", "rusak"),
        ("nama,lat,lon\n" + "A,34,-118\n" * 25_000, "terlalu besar"),
    ],
)
def test_kesalahan_menyebut_letaknya(text, message):
    with pytest.raises(SpkluError, match=message):
        read_candidates(text)
