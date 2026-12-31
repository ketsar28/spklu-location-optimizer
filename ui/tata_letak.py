"""Bagian yang dipakai semua halaman: gaya, kepala, kaki, tabel, angka, dan grafik."""

import re
from html import escape
from pathlib import Path

import streamlit as st

from .komponen import component

REPO = "https://github.com/ketsar28/spklu-location-optimizer"
STYLE = Path(__file__).parent / "gaya.css"
_MENU = component("menu")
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


def page_header(title: str, lead: str, tiles: tuple[str, str, str]) -> None:
    """Judul halaman dengan tiga baris petak hias.

    Satu huruf satu petak: p putih, b biru, o oranye, m oranye muda, k kuning, t tanpa petak.
    """
    order = iter(range(99))
    rows = "".join(
        "<div>"
        + "".join(f'<i class="{tone}" style="--n:{next(order)}"></i>' for tone in row)
        + "</div>"
        for row in tiles
    )
    st.html(
        f'<header class="kepala"><div><h1>{escape(title)}</h1><p>{escape(lead)}</p></div>'
        f'<div class="petak" aria-hidden="true">{rows}</div></header>'
    )


def footer() -> None:
    st.html(
        f"""<footer class="kaki">
        <span>Muhammad Ketsar Ali Abi Wahid</span>
        <span><a href="{REPO}" target="_blank" rel="noopener">Kode sumber di GitHub</a></span>
        </footer>"""
    )
    _MENU(key="menu_hp")


def verdict(title: str, detail: str, short: bool) -> None:
    """Kesimpulan satu kalimat. Oranye bila kekurangan, biru bila cukup."""
    kind = "putusan kurang" if short else "putusan"
    st.html(f'<p class="{kind}"><b>{escape(title)}</b><span>{escape(detail)}</span></p>')


def numbers(items: list[dict], key: str) -> None:
    """Deretan angka. Tiap isi: label, value atau text, note, tone, before, after, digits."""
    _NUMBERS(key=key, data={"items": items})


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
        f'<div class="tabel" tabindex="0" role="region" aria-label="{escape(label)}">'
        f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )
