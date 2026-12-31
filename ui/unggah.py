"""Kotak unggah: klik, seret ke mana saja di halaman, atau tempel dengan Ctrl+V."""

from collections.abc import Callable

from .komponen import component

_UPLOAD = component(
    "unggah",
    html="""
<label class="kotak" tabindex="0">
  <input type="file" accept=".csv,.tsv,.txt,text/csv,text/plain" tabindex="-1">
  <b></b>
  <span>Klik untuk memilih berkas, seret ke mana saja di halaman ini, atau tekan Ctrl+V.</span>
  <span class="galat" role="alert" hidden></span>
</label>
""",
)


def upload_box(title: str, on_load: Callable[[], None], key: str) -> None:
    """Mengirim isi baru lewat st.session_state[key].loaded, berisi name dan text."""
    _UPLOAD(key=key, data={"title": title}, on_loaded_change=on_load)
