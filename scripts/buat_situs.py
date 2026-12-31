"""Membuat halaman pengenalan statis untuk mesin pencari, dalam dua bahasa.

Streamlit mengirim halaman kosong ke mesin pencari, sehingga isi aplikasinya sulit ditemukan.
Halaman ini berisi teks biasa, cepat dibuka, dan mengarah ke aplikasi.

    python scripts/buat_situs.py            # hasilnya di situs/hasil/

Alur kerja Rilis memasukkan hasilnya ke image, lalu nginx menyajikannya di /info/.
Hanya memakai pustaka bawaan Python.
"""

import json
import shutil
from array import array
from datetime import date
from html import escape
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
SOURCE, OUTPUT = ROOT / "situs", ROOT / "situs" / "hasil"
APP = "https://spklu.ketsarali.my.id"
SITE = f"{APP}/info/"
APP_PAGES = ("", "rencana", "cek", "biaya", "stasiun", "cara-kerja")
REPO = "https://github.com/ketsar28/spklu-location-optimizer"
UNIT = 20_000  # satuan di static/beranda.bin
SCALE = 1_000  # satuan di gambar SVG
IMAGES = ("rencana.webp", "cek.webp")


def outline(count: int) -> tuple[str, str]:
    """Garis batas negara bagian dari data Beranda, sebagai jalur SVG beserta kotaknya."""
    numbers = array("h")
    numbers.frombytes((ROOT / "static" / "beranda.bin").read_bytes()[: count * 8])
    spots = [
        (round(x * SCALE / UNIT), round(-y * SCALE / UNIT))
        for x, y in zip(numbers[::2], numbers[1::2], strict=True)
    ]
    path, last = [], None
    for start, end in zip(spots[::2], spots[1::2], strict=True):
        path.append(("" if start == last else f"M{start[0]} {start[1]}") + f"L{end[0]} {end[1]}")
        last = end
    left, right = min(x for x, _ in spots), max(x for x, _ in spots)
    top, bottom = min(y for _, y in spots), max(y for _, y in spots)
    return "".join(path), f"{left - 30} {top - 30} {right - left + 60} {bottom - top + 60}"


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
    border, box = outline(home["bagian"][0])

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
        "batas": border,
        "kotak": box,
        "titik": "".join(
            f'<circle r="26" cx="{round(x * SCALE)}" cy="{round(-y * SCALE)}" '
            f'style="--urut:{order}"/>'
            for order, (x, y, *_) in enumerate(home["lokasi"])
        ),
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
