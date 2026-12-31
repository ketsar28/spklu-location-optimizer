import streamlit as st

from ui.komponen import component

PAGES = ("rencana", "cek", "biaya", "stasiun")

_HOME = component("beranda", parts=("papan", "tantangan"))

with st.container(key="beranda"):
    opened = _HOME(key="beranda_isi", on_buka_change=lambda: None).buka

if opened in PAGES:
    st.switch_page(f"app_pages/{opened}.py")
