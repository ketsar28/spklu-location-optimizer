"""Kiriman yang rusak, kiriman bertubi-tubi, dan pintu yang harus tertutup."""

import re
import threading
import time
from pathlib import Path

import pytest

from spklu.candidates import read_candidates
from spklu.errors import SpkluError
from spklu.export import _safe
from ui.antrean import Queue
from ui.masukan import read_file, read_point

ROOT = Path(__file__).parents[2]
NGINX = (ROOT / "infra" / "nginx.conf").read_text(encoding="utf-8")
NAN, INF = float("nan"), float("inf")


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def spend(queue, clock, address, seconds):
    with queue.turn(address):
        clock.now += seconds


def test_jatah_hitungan_habis_lalu_pulih(clock):
    queue = Queue(budget=20, window=100, clock=clock)
    spend(queue, clock, "1.1.1.1", 12)
    spend(queue, clock, "1.1.1.1", 12)
    with pytest.raises(SpkluError, match="Terlalu banyak"):
        spend(queue, clock, "1.1.1.1", 1)
    spend(queue, clock, "2.2.2.2", 1)  # pengunjung lain tidak ikut terhalang
    clock.now += 100
    spend(queue, clock, "1.1.1.1", 1)


def test_satu_alamat_tidak_bisa_memenuhi_antrean():
    queue = Queue(waiting=2, patience=5)
    hold, ready = threading.Event(), threading.Event()

    def slow():
        with queue.turn("1.1.1.1"):
            ready.set()
            hold.wait(5)

    workers = [threading.Thread(target=slow) for _ in range(2)]
    workers[0].start()
    assert ready.wait(5)
    workers[1].start()
    while queue._lines["1.1.1.1"][0] < 2:
        time.sleep(0.01)
    with pytest.raises(SpkluError, match="Terlalu banyak"), queue.turn("1.1.1.1"):
        pass
    hold.set()
    for worker in workers:
        worker.join(5)
    assert not queue._lines


def test_pengunjung_lain_hanya_menunggu_satu_hitungan():
    queue, order, hold, ready = Queue(patience=5), [], threading.Event(), threading.Event()

    def work(address, wait=False):
        with queue.turn(address):
            order.append(address)
            if wait:
                ready.set()
                hold.wait(5)

    flood = [threading.Thread(target=work, args=("1.1.1.1", i == 0)) for i in range(5)]
    flood[0].start()
    assert ready.wait(5)
    other = threading.Thread(target=work, args=("2.2.2.2",))
    for worker in (*flood[1:], other):
        worker.start()
    while len(queue._turn._cond._waiters) < 1 or len(queue._lines) < 2:
        time.sleep(0.01)
    hold.set()
    for worker in (*flood, other):
        worker.join(5)
    assert order.index("2.2.2.2") <= 2
    assert len(order) == 6


def test_antrean_yang_macet_tidak_ditunggu_selamanya():
    queue = Queue(patience=0.05)
    with queue.turn(""), pytest.raises(SpkluError, match="ramai"), queue.turn("2.2.2.2"):
        pass
    with queue.turn("2.2.2.2"):  # giliran kembali tersedia
        pass


def test_giliran_dilepas_walau_hitungannya_gagal():
    queue = Queue(patience=0.05)
    with pytest.raises(ZeroDivisionError), queue.turn("1.1.1.1"):
        raise ZeroDivisionError
    with queue.turn("1.1.1.1"):
        pass


def test_muat_ulang_bertubi_tubi_ditahan(clock):
    queue = Queue(visits=3, visit_window=10, clock=clock)
    assert [queue.visit("1.1.1.1") for _ in range(4)] == [True, True, True, False]
    assert queue.visit("2.2.2.2")
    assert all(queue.visit("") for _ in range(10))  # tanpa nginx tidak ada jatah per alamat
    clock.now += 10
    assert queue.visit("1.1.1.1")
    assert set(queue._seen) == {"1.1.1.1"}  # catatan lama dibuang


@pytest.mark.parametrize(
    "value",
    [None, 5, "x", [], {}, {"latitude": 40}]
    + [
        {"latitude": a, "longitude": b}
        for a, b in [(NAN, 0), (0, NAN), (INF, 0), (0, INF), ("40", "-100"), ([1], {}), (True, 1)]
    ]
    + [{"latitude": 10**400, "longitude": 0}, {"latitude": 0, "longitude": 10**400}],
)
def test_titik_rusak_diabaikan(value):
    assert read_point(value) is None


def test_titik_benar_dibaca():
    assert read_point({"latitude": 40, "longitude": -100.5, "id": 1}) == (40.0, -100.5)


@pytest.mark.parametrize(
    "value",
    [None, 5, "x", [], {}, {"name": "a"}, {"name": 1, "text": "a"}, {"name": "a", "text": []}],
)
def test_berkas_rusak_diabaikan(value):
    assert read_file(value) is None


def test_nama_berkas_dipendekkan():
    assert read_file({"name": "a" * 5000, "text": "isi"}) == ("a" * 100, "isi")


def test_huruf_tak_terlihat_dibuang_dari_nama_calon():
    rows = read_candidates('nama,lat,lon\n"\u202ea\u200bb\n=1+1\x00",40,-100')
    assert rows["name"].tolist() == ["ab =1+1"]


@pytest.mark.parametrize("text", ["=1+1", "+1", "-1", "@a", "\t=1", "\n=1", "＝1+1", "＠a"])
def test_rumus_di_unduhan_tidak_dijalankan(text):
    assert _safe(text).startswith("'")


def test_nginx_hanya_meneruskan_halaman_yang_ada():
    pattern = re.compile(re.search(r"location ~ (\^/\(\(rencana\S+) \{", NGINX).group(1))
    pages = re.findall(r'url_path="([^"]+)"', (ROOT / "spklu_app.py").read_text(encoding="utf-8"))
    assert len(pages) >= 5
    assert all(pattern.search(f"/{page}") for page in ("", *pages))
    for path in ("/.env", "/.git/config", "/wp-login.php", "/rencana/x", "/cekx", "/admin"):
        assert not pattern.search(path)
    assert re.search(r"location / \{ return 404; \}", NGINX)
    for closed in ("upload_file", "agent", "metrics"):
        assert f"/_stcore/{closed} {{ proxy_pass" not in NGINX


def test_nginx_mengirim_alamat_pengunjung_yang_asli():
    stream = NGINX.split("location = /_stcore/stream {")[1].split("}")[0]
    assert "proxy_set_header X-Alamat-Pengunjung $remote_addr;" in stream
