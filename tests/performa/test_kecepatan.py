"""Mengukur kecepatan mesin, API, dan halaman. Selesai sekitar satu menit.

Jalankan dengan: pytest -m performa -s
Batasnya dibuat longgar supaya hanya kemunduran besar yang menggagalkan tes.
"""

import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from spklu import planning
from spklu.planning import Settings, make_plan

pytestmark = pytest.mark.performa
ROOT = Path(__file__).resolve().parents[2]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def warm():
    planning.supply(10)


@pytest.mark.parametrize(
    ("name", "settings", "limit"),
    [
        ("California, 30 lokasi", Settings(states=("CA",), sites=30), 5),
        ("Seluruh AS, 50 lokasi", Settings(sites=50), 20),
        ("Seluruh AS, 200 lokasi", Settings(sites=200), 30),
    ],
)
def test_waktu_menyusun_rencana(warm, name, settings, limit):
    begin = time.perf_counter()
    plan = make_plan(settings)
    spent = time.perf_counter() - begin
    print(f"\n{name}: {spent:.2f} detik, celah {plan.gap:.2%}")
    assert spent < limit


@pytest.fixture(scope="module")
def api():
    port = free_port()
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", f"--port={port}", "--log-level=error"],
        cwd=ROOT,
    )
    address = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{address}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        yield address
    finally:
        server.terminate()
        server.wait(10)


@pytest.mark.parametrize(
    ("name", "method", "path", "body", "total", "limit"),
    [
        ("cek wilayah", "GET", "/v1/areas/93535", None, 200, 2),
        ("biaya", "POST", "/v1/cost", {}, 200, 2),
        ("ringkasan stasiun", "GET", "/v1/stations/summary?state=TX", None, 100, 3),
        ("rencana Nevada", "POST", "/v1/plan", {"sites": 10, "states": ["NV"]}, 20, 10),
    ],
)
def test_api_dengan_20_pengguna_bersamaan(api, name, method, path, body, total, limit):
    limits = httpx.Limits(max_connections=20)
    with httpx.Client(base_url=api, timeout=60, limits=limits) as client:

        def ask(_):
            begin = time.perf_counter()
            reply = client.request(method, path, json=body)
            return reply.status_code, time.perf_counter() - begin

        ask(0)
        begin = time.perf_counter()
        with ThreadPoolExecutor(20) as pool:
            replies = list(pool.map(ask, range(total)))
        whole = time.perf_counter() - begin
    times = sorted(spent for _, spent in replies)
    p95 = times[int(0.95 * len(times)) - 1]
    print(
        f"\n{name}: {total / whole:.0f} permintaan per detik, "
        f"tengah {statistics.median(times) * 1000:.0f} ms, p95 {p95 * 1000:.0f} ms"
    )
    assert {status for status, _ in replies} == {200}
    assert p95 < limit


def test_ukuran_unduhan_beranda():
    """Berkas yang diunduh pengunjung pertama untuk papan dan tantangan, sebelum dikompres."""
    size = sum(
        (ROOT / "static" / name).stat().st_size for name in ("beranda.json", "tantangan.json")
    )
    print(f"\ndata Beranda: {size / 1000:.0f} KB")
    assert size < 200_000
