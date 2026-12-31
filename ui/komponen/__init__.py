"""Berkas HTML, CSS, dan JavaScript untuk komponen peramban."""

from pathlib import Path

import streamlit as st

FOLDER = Path(__file__).parent


def read(name: str) -> str:
    return (FOLDER / name).read_text(encoding="utf-8")


def component(name: str, *, html: str | None = None, extra_css: str = "", parts: tuple = ()):
    """Mendaftarkan komponen dari berkas senama, beserta `dasar.js` dan berkas di `parts`."""
    return st.components.v2.component(
        name,
        html=html or read(f"{name}.html"),
        css=extra_css + "\n" + read(f"{name}.css"),
        js="\n".join(read(f"{part}.js") for part in ("dasar", *parts, name)),
    )
