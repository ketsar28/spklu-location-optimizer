"""Menjalankan setiap halaman tanpa peramban dan memeriksa isinya."""

import json

import pytest
from streamlit.testing.v1 import AppTest

PLAN = "app_pages/rencana.py"
CHECK = "app_pages/cek.py"
COST = "app_pages/biaya.py"
STATIONS = "app_pages/stasiun.py"


def open_page(path=None, **params):
    app = AppTest.from_file("../../spklu_app.py", default_timeout=60)
    app.run()
    if path:
        for key, value in params.items():
            app.query_params[key] = value
        app.switch_page(path).run()
    assert not app.exception
    return app


def data_of(app, key):
    """Data yang dikirim ke komponen peramban dengan kunci tertentu."""
    for element in app.get("bidi_component"):
        if f"-{key}-" in element.proto.id or element.proto.id.endswith(f"-{key}"):
            return json.loads(element.proto.json)
    raise AssertionError(f"Komponen {key} tidak ada")


def text_of(app):
    return " ".join(element.proto.body for element in app.get("html"))


@pytest.mark.parametrize("path", [None, PLAN, CHECK, COST, STATIONS, "app_pages/cara_kerja.py"])
def test_semua_halaman_terbuka_tanpa_galat(path):
    app = open_page(path)
    assert not app.error
    assert "Muhammad Ketsar" in text_of(app)


def test_rencana_mengikuti_isian():
    app = open_page(PLAN)
    assert len(data_of(app, "peta_rencana")["sites"]) == 30
    app.slider(key="atur_sites").set_value(5)
    app.multiselect(key="atur_states").set_value(["NV"])
    app.button[0].click().run()
    sites = data_of(app, "peta_rencana")["sites"]
    assert len(sites) == 5
    assert all(site["title"].endswith(", NV") for site in sites)
    assert app.query_params["wilayah"] in ("NV", ["NV"])


def test_rencana_dibuka_dari_tautan():
    app = open_page(PLAN, wilayah="OR,WA", lokasi="7", radius="15", tujuan="cepat", naik="50")
    data = data_of(app, "peta_rencana")
    assert (len(data["sites"]), data["radius"]) == (7, 15)
    assert app.slider(key="atur_sites").value == 7
    assert app.radio(key="atur_goal").value == "cepat"


def test_tautan_yang_rusak_memakai_nilai_bawaan():
    app = open_page(PLAN, wilayah="ZZ", lokasi="abc", radius="9999", tujuan="<b>", naik="-1")
    data = data_of(app, "peta_rencana")
    assert (len(data["sites"]), data["radius"]) == (30, 50)


def test_wilayah_berulang_di_tautan_dihitung_sekali():
    app = open_page(PLAN, wilayah="NV," * 300, lokasi="5")
    assert app.multiselect(key="atur_states").value == ["NV"]


def test_lokasi_wajib_yang_salah_dijelaskan():
    app = open_page(PLAN)
    app.text_input(key="wajib").set_value("00000")
    app.button[0].click().run()
    assert "00000" in app.error[0].value


def test_lokasi_wajib_ikut_terpilih():
    app = open_page(PLAN)
    app.text_input(key="wajib").set_value("93535, 90012")
    app.button[0].click().run()
    titles = [site["title"][:5] for site in data_of(app, "peta_rencana")["sites"]]
    assert {"93535", "90012"} <= set(titles)


def test_cek_menghitung_kode_pos():
    app = open_page(CHECK, kode="10001")
    assert data_of(app, "peta_cek")["label"] == "10001"
    assert "New York" in text_of(app)


def test_cek_menolak_kode_pos_yang_tidak_ada():
    app = open_page(CHECK)
    app.text_input(key="kode").set_value("00000").run()
    assert "tidak ditemukan" in app.error[0].value


def test_simulasi_menaikkan_kebutuhan():
    app = open_page(CHECK)
    before = data_of(app, "angka_andai")["items"]
    assert before[0]["value"] == before[1]["value"]
    app.slider(key="andai_mobil").set_value(100).run()
    after = data_of(app, "angka_andai")["items"]
    assert after[1]["value"] > after[0]["value"]


def test_biaya_tarif_naik_mempercepat_balik_modal():
    app = open_page(COST)
    assert "belum kembali" in text_of(app)
    app.number_input[0].set_value(0.8).run()
    assert "Modal kembali dalam" in text_of(app)


def test_biaya_menolak_daya_yang_tidak_masuk_akal():
    app = open_page(COST)
    average = next(field for field in app.number_input if "rata-rata" in field.label)
    average.set_value(200).run()
    assert "Daya rata-rata" in app.error[0].value


def test_stasiun_disaring_dan_dibagi_zona():
    app = open_page(STATIONS)
    everything = data_of(app, "angka_stasiun")["items"][0]["value"]
    assert data_of(app, "peta_stasiun")["totals"][-1] == everything
    app.multiselect[0].set_value(["TX"])
    app.slider[0].set_value(4).run()
    assert 0 < data_of(app, "angka_stasiun")["items"][0]["value"] < everything
    assert len(data_of(app, "peta_stasiun")["zones"]) == 4


def test_saringan_kosong_memberi_penjelasan():
    app = open_page(STATIONS)
    app.multiselect[0].set_value(["WY"])
    app.multiselect[1].set_value(["Dirt Road"]).run()
    assert not app.exception
