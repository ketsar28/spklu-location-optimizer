import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


def test_kesehatan(client):
    reply = client.get("/health")
    assert reply.status_code == 200 and reply.json()["status"] == "ok"


def test_rencana(client):
    reply = client.post("/v1/plan", json={"sites": 5, "states": ["NV"]})
    assert reply.status_code == 200
    body = reply.json()
    assert len(body["sites"]) == 5
    assert body["reached"] >= body["simple_choice"]
    assert 0 < body["reached_share"] <= 1 and body["max_gap"] < 0.01


def test_rencana_dengan_calon_sendiri(client):
    spots = [{"name": "A", "latitude": 41.90, "longitude": -87.68}]
    body = client.post(
        "/v1/plan", json={"sites": 1, "goal": "penduduk", "candidates": spots}
    ).json()
    assert body["sites"][0]["zip"] == "A"


def test_wilayah(client):
    body = client.get("/v1/areas/90012").json()
    assert body["city"] == "Los Angeles" and body["state"] == "CA"
    assert body["need"] > 0 and 0 <= body["unmet_share"] <= 1 and len(body["factors"]) == 5


def test_ubah_ciri_wilayah(client):
    body = client.post("/v1/areas/90012/what-if", json={"electric_growth": 1}).json()
    assert body["after"] > body["before"]


def test_biaya(client):
    body = client.post("/v1/cost", json={"ports": 4, "years": 12}).json()
    assert body["investment"] == 4 * 178_000 and len(body["cumulative"]) == 13


def test_ringkasan_stasiun(client):
    every = client.get("/v1/stations/summary").json()
    some = client.get(
        "/v1/stations/summary", params={"state": ["CA", "NV"], "kind": "cepat"}
    ).json()
    assert 0 < some["stations"] < every["stations"] and some["states"] == 2


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/plan", {"sites": 0}),
        ("/v1/plan", {"radius_km": 500}),
        ("/v1/plan", {"states": ["XX"]}),
        ("/v1/plan", {"goal": "untung"}),
        ("/v1/plan", {"warna": "biru"}),
        ("/v1/plan", {"required": ["00000"]}),
        ("/v1/areas/00000/what-if", {}),
        ("/v1/areas/90012/what-if", {"population": -5}),
        ("/v1/cost", {"port_kw": 50, "average_kw": 60}),
    ],
)
def test_permintaan_salah_dijawab_422(client, path, body):
    reply = client.post(path, json=body)
    assert reply.status_code == 422 and reply.json()["detail"]


def test_nan_ditolak_tanpa_galat_server(client):
    reply = client.post(
        "/v1/cost", content='{"price_kwh": NaN}', headers={"Content-Type": "application/json"}
    )
    assert reply.status_code == 422


def test_saringan_salah_ditolak(client):
    assert client.get("/v1/stations/summary", params={"state": "ZZ"}).status_code == 422
    assert client.get("/v1/stations/summary", params={"kind": "nuklir"}).status_code == 422
    assert client.get("/v1/areas/abc").status_code == 422
