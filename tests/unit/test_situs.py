"""Halaman pengenalan untuk mesin pencari."""

import json
import re

import pytest

from scripts import buat_situs

TEXTS = json.loads((buat_situs.SOURCE / "teks.json").read_text(encoding="utf-8"))
HOME = json.loads((buat_situs.ROOT / "static" / "beranda.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("language", ["id", "en"])
def test_halaman_lengkap_untuk_mesin_pencari(language):
    page = buat_situs.build_page(language, TEXTS, HOME)
    assert "$" not in page
    assert not re.search(r"<script(?![^>]*(src=|json))", page)  # dilarang oleh aturan di nginx
    assert len(TEXTS[language]["judul"]) <= 65
    assert 110 <= len(TEXTS[language]["uraian"]) <= 165
    assert page.count("<h1>") == 1
    data = re.search(r'ld\+json">(.*?)</script>', page, re.S).group(1)
    assert {item["@type"] for item in json.loads(data)["@graph"]} == {"WebApplication", "FAQPage"}


def test_kedua_bahasa_berisi_bagian_yang_sama():
    assert TEXTS["id"].keys() == TEXTS["en"].keys()
    for key in ("langkah", "tanya"):
        assert len(TEXTS["id"][key]) == len(TEXTS["en"][key])


def test_peta_situs_memuat_pengenalan_dan_semua_halaman():
    content = buat_situs.site_map(TEXTS)
    assert content.count("<loc>") == 2 + 6
