"""Pintu masuk aplikasi web. Jalankan dengan: streamlit run spklu_app.py"""

import streamlit as st

from ui.muat_ulang import refresh_modules

refresh_modules()

from ui.data import QUEUE, visitor  # noqa: E402
from ui.tata_letak import footer, load_style, rack  # noqa: E402

st.set_page_config(page_title="SPKLU Optimizer", page_icon="static/logo.svg", layout="wide")
if not QUEUE.visit(visitor()):
    st.warning("Terlalu banyak permintaan dari jaringan Anda. Tunggu sebentar, lalu muat ulang.")
    st.stop()

PAGES = [
    st.Page("app_pages/beranda.py", title="Beranda", default=True),
    st.Page("app_pages/rencana.py", title="Rencana lokasi", url_path="rencana"),
    st.Page("app_pages/cek.py", title="Cek wilayah", url_path="cek"),
    st.Page("app_pages/biaya.py", title="Biaya", url_path="biaya"),
    st.Page("app_pages/stasiun.py", title="Stasiun", url_path="stasiun"),
    st.Page("app_pages/cara_kerja.py", title="Cara kerja", url_path="cara-kerja"),
]
page = st.navigation(PAGES, position="hidden")

load_style()
rack(PAGES, page)
page.run()
footer()
