"""Membuat halaman pengenalan statis untuk mesin pencari, dalam dua bahasa.

Streamlit mengirim halaman kosong ke mesin pencari, sehingga isi aplikasinya sulit ditemukan.
Halaman ini berisi teks biasa, cepat dibuka, dan mengarah ke aplikasi.

    python scripts/buat_situs.py            # hasilnya di situs/hasil/

Alur kerja Rilis memasukkan hasilnya ke image, lalu nginx menyajikannya di /info/.
Hanya memakai pustaka bawaan Python.
"""

import json
import shutil
from datetime import date
from html import escape
from math import ceil, cos, pi, sin
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
SOURCE, OUTPUT = ROOT / "situs", ROOT / "situs" / "hasil"
APP = "https://spklu.ketsarali.my.id"
SITE = f"{APP}/info/"
APP_PAGES = ("", "rencana", "cek", "biaya", "stasiun", "cara-kerja")
REPO = "https://github.com/ketsar28/spklu-location-optimizer"
IMAGES = ("rencana.webp", "cek.webp")


def board(home: dict) -> tuple[str, str]:
    """Papan segi enam dari data Beranda sebagai SVG, beserta kotaknya."""
    size = home["sisi"] * 0.94
    corners = " ".join(
        f"{size * cos(k * pi / 3 + pi / 6):.0f},{size * sin(k * pi / 3 + pi / 6):.0f}"
        for k in range(6)
    )
    worst = max(tile[3] for tile in home["petak"])
    left, right = (pick(tile[0] for tile in home["petak"]) for pick in (min, max))
    top, bottom = (pick(-tile[1] for tile in home["petak"]) for pick in (min, max))
    shapes = "".join(
        f'<use href="#p" x="{x}" y="{-y}"'
        + (' class="b"' if picked else f' class="o{min(4, ceil((short / worst) ** 0.42 * 6))}"')
        + f' style="--u:{round((x - left) / 25)}"/>'
        for x, y, _, short, picked, _ in home["petak"]
    )
    drawing = f'<defs><polygon id="p" points="{corners}"/></defs>{shapes}'
    return drawing, f"{left - 50} {top - 50} {right - left + 100} {bottom - top + 100}"


def structured_data(text: dict, address: str, language: str) -> str:
    """Keterangan untuk mesin pencari menurut schema.org."""
    app = {
        "@type": "WebApplication",
        "name": "SPKLU Optimizer",
        "url": APP,
        "description": text["uraian"],
        "applicationCategory": "BusinessApplication",
        "operatingSystem": "Any",
        "inLanguage": "id",
        "isAccessibleForFree": True,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "image": f"{SITE}bagikan.png",
        "author": {"@type": "Person", "name": "Muhammad Ketsar Ali Abi Wahid"},
        "areaServed": {"@type": "Country", "name": "United States"},
    }
    questions = [
        {
            "@type": "Question",
            "name": question,
            "acceptedAnswer": {"@type": "Answer", "text": answer},
        }
        for question, answer in text["tanya"]
    ]
    faq = {"@type": "FAQPage", "url": address, "inLanguage": language, "mainEntity": questions}
    content = {"@context": "https://schema.org", "@graph": [app, faq]}
    return json.dumps(content, ensure_ascii=False).replace("</", "<\\/")


def build_page(language: str, texts: dict, home: dict) -> str:
    text, other = texts[language], "en" if language == "id" else "id"
    address, root = SITE + text["alamat"], "../" if text["alamat"] else ""
    drawing, box = board(home)

    def percent(value: float) -> str:
        shown = f"{value:.1%}"
        return shown.replace(".", ",") if language == "id" else shown

    values = {key: escape(value) for key, value in text.items() if isinstance(value, str)}
    values |= {
        "bahasa": language,
        "bahasa_lain": other,
        "lokal": "id_ID" if language == "id" else "en_US",
        "kanonik": address,
        "alamat_lain": SITE + texts[other]["alamat"],
        "situs": SITE,
        "akar": root,
        "aplikasi": APP,
        "repo": REPO,
        "gaya": (SOURCE / "gaya.css")
        .read_text(encoding="utf-8")
        .replace("HURUF", f"{root}overpass.woff2"),
        "data_terstruktur": structured_data(text, address, language),
        "papan": drawing,
        "kotak": box,
        "angka": json.dumps({name: home[name] for name in ("kurva", "ramai")}),
        "langkah": "".join(
            f"<div><dt>{escape(title)}</dt><dd>{escape(body)}</dd></div>"
            for title, body in text["langkah"]
        ),
        "tanya": "".join(
            f"<details><summary>{escape(question)}</summary><p>{escape(answer)}</p></details>"
            for question, answer in text["tanya"]
        ),
    }
    for name in ("kurva", "ramai"):
        share = home[name][49]
        values |= {f"awal_{name}": percent(share), f"lebar_{name}": f"{share * 200:.1f}%"}
    return Template((SOURCE / "templat.html").read_text(encoding="utf-8")).substitute(values)


def site_map(texts: dict) -> str:
    links = "".join(
        f'<xhtml:link rel="alternate" hreflang="{language}" href="{SITE}{text["alamat"]}"/>'
        for language, text in texts.items()
    )
    pages = "".join(
        f"<url><loc>{SITE}{text['alamat']}</loc><lastmod>{date.today()}</lastmod>{links}</url>"
        for text in texts.values()
    )
    pages += "".join(f"<url><loc>{APP}/{page}</loc></url>" for page in APP_PAGES)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        f'xmlns:xhtml="http://www.w3.org/1999/xhtml">{pages}</urlset>\n'
    )


def main() -> None:
    texts = json.loads((SOURCE / "teks.json").read_text(encoding="utf-8"))
    home = json.loads((ROOT / "static" / "beranda.json").read_text(encoding="utf-8"))
    shutil.rmtree(OUTPUT, ignore_errors=True)
    for language, text in texts.items():
        folder = OUTPUT / text["alamat"]
        folder.mkdir(parents=True, exist_ok=True)
        page = build_page(language, texts, home)
        (folder / "index.html").write_text(page, encoding="utf-8")
        print(f"{folder / 'index.html'}: {len(page.encode()) / 1000:.0f} KB")
    (OUTPUT / "sitemap.xml").write_text(site_map(texts), encoding="utf-8")
    (OUTPUT / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\n\nSitemap: {APP}/sitemap.xml\n", encoding="utf-8"
    )
    for name in ("overpass.woff2", "logo.svg", "nama.svg"):
        shutil.copy(ROOT / "static" / name, OUTPUT)
    for name in IMAGES:
        shutil.copy(ROOT / "docs" / "gambar" / name, OUTPUT)
    # Gambar untuk dibagikan, dan berkas verifikasi mesin pencari bila ada.
    shutil.copytree(SOURCE / "publik", OUTPUT, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
