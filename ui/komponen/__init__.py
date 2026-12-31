"""Berkas HTML, CSS, dan JavaScript untuk komponen peramban."""

from pathlib import Path

import streamlit as st

FOLDER = Path(__file__).parent


def read(name: str) -> str:
    return (FOLDER / name).read_text(encoding="utf-8")


def component(name: str, *, html: str | None = None, extra_css: str = ""):
    """Mendaftarkan komponen dari berkas senama. `dasar.js` selalu disertakan."""
    return st.components.v2.component(
        name,
        html=html or read(f"{name}.html"),
        css=extra_css + "\n" + read(f"{name}.css"),
        js=read("dasar.js") + "\n" + read(f"{name}.js"),
    )
