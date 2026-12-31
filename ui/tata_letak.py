"""Bagian yang dipakai semua halaman: gaya, kepala, kaki, tabel, angka, dan grafik."""

import re
import time
from html import escape
from pathlib import Path

import streamlit as st

from .komponen import component

REPO = "https://github.com/ketsar28/spklu-location-optimizer"
STYLE = Path(__file__).parent / "gaya.css"
_NUMBERS = component("angka")
_CHART = component("grafik")


def angka(value: float, digits: int = 0) -> str:
    """Angka dengan titik ribuan dan koma desimal."""
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def persen(value: float, digits: int = 0) -> str:
    return f"{angka(value * 100, digits)}%"


def dolar(value: float) -> str:
    """Dolar yang diringkas: $1,4 juta, $320 ribu, atau $85."""
    sign, size = "-" if value < 0 else "", abs(value)
    if size >= 999_500:
        return f"{sign}${angka(size / 1e6, 0 if size >= 1e8 else 2 if size < 1e7 else 1)} juta"
    return f"{sign}${angka(size / 1e3)} ribu" if size >= 1_000 else f"{sign}${angka(size)}"


def polos(text: object) -> str:
    """Teks dari pengunjung, supaya tautan atau gambar di dalamnya tidak ikut ditampilkan."""
    return re.sub(r"([\\`*_{}\[\]()<>#!|~$:])", r"\\\1", str(text)[:300])


def load_style() -> None:
    st.html(STYLE)


def rack(pages: list, current) -> None:
    """Menu berupa rak petak di bawah layar. Petak halaman yang dibuka terangkat."""
    short = {"Rencana lokasi": "Rencana", "Cek wilayah": "Wilayah"}
    order = next(i for i, page in enumerate(pages, 1) if page.url_path == current.url_path)
    st.html('<img class="nama" src="app/static/nama.svg" alt="SPKLU Optimizer">')
    with st.container(key="rak", horizontal=True):
        for page in pages:
            st.page_link(page, label=short.get(page.title, page.title))
    st.html(
        f"<style>.st-key-rak > :nth-child({order}) a {{ background: var(--kuning); "
        "transform: translateY(-9px); box-shadow: 0 7px 0 #c08f00; "
        "animation: angkat 0.55s var(--lenting); }}</style>".replace("}}", "}")
    )


def page_header(title: str, lead: str, tiles: tuple[str, str, str]) -> None:
    """Judul di tengah meja, diapit petak hias di kiri dan kanannya.

    Satu huruf satu petak: p putih, b biru, o oranye, m oranye muda, k kuning, t tanpa petak.
    """
    order = iter(range(99))

    def side(name: str, part: slice) -> str:
        rows = "".join(
            "<div>"
            + "".join(f'<i class="{tone}" style="--n:{next(order)}"></i>' for tone in row[part])
            + "</div>"
            for row in tiles
        )
        return f'<div class="petak {name}" aria-hidden="true">{rows}</div>'

    st.html(
        f'<header class="kepala">{side("kiri", slice(0, 4))}'
        f"<div><h1>{escape(title)}</h1><p>{escape(lead)}</p></div>"
        f"{side('kanan', slice(5, 9))}</header>"
    )


def card(name: str):
    """Kotak berlatar putih untuk satu bagian halaman."""
    return st.container(key=f"kotak_{name}")


def footer() -> None:
    st.html(
        f"""<footer class="kaki">
        <span>Muhammad Ketsar Ali Abi Wahid</span>
        <span><a href="{REPO}" target="_blank" rel="noopener">Kode sumber di GitHub</a></span>
        </footer>"""
    )


def verdict(title: str, detail: str, short: bool) -> None:
    """Kesimpulan satu kalimat. Oranye bila kekurangan, biru bila cukup."""
    kind = "putusan kurang" if short else "putusan"
    st.html(f'<p class="{kind}"><b>{escape(title)}</b><span>{escape(detail)}</span></p>')


def numbers(items: list[dict], key: str, reveal: bool = False) -> None:
    """Deretan angka. Tiap isi: label, value atau text, note, tone, before, after, digits.

    Dengan `reveal`, layar digulir ke kesimpulan bila letaknya masih di bawah.
    """
    _NUMBERS(key=key, data={"items": items, "tuju": time.time() if reveal else None})


def chart(data: dict, key: str) -> None:
    """Grafik. Bentuk `data` dijelaskan di docs/konteks/tampilan.md."""
    _CHART(key=key, data=data)


def table(columns: list[tuple[str, str]], rows: list[list], label: str) -> None:
    """Tabel ringan. Kolom berisi (judul, jenis), dengan jenis "", "angka", atau "tambahan".

    Sel berupa pasangan (isi, keterangan) ditulis dua baris. Kolom "tambahan" hilang di HP.
    """

    def cell(value, kind, tag="td"):
        text = escape(str(value[0] if isinstance(value, tuple) else value))
        if isinstance(value, tuple):
            text += f"<small>{escape(str(value[1]))}</small>"
        return f'<{tag} class="{kind}">{text}</{tag}>' if kind else f"<{tag}>{text}</{tag}>"

    head = "".join(cell(title, kind, "th") for title, kind in columns)
    body = "".join(
        "<tr>" + "".join(cell(v, kind) for v, (_, kind) in zip(row, columns, strict=True)) + "</tr>"
        for row in rows
    )
    st.html(
        f'<div class="tabel"><div tabindex="0" role="region" aria-label="{escape(label)}">'
        f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></div>"
    )
