"""Membuang modul lama dari memori saat berkasnya berubah.

Streamlit Cloud mengambil berkas baru tanpa memulai ulang server. Tanpa langkah ini, halaman baru
bisa memanggil modul versi lama yang masih tersimpan di memori.
"""

import os
import sys
import threading
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("spklu", "ui")

_lock = threading.Lock()
_last = None


def fingerprint(root: Path = ROOT) -> tuple:
    """Waktu ubah dan ukuran setiap berkas kode, termasuk HTML, CSS, dan JavaScript komponen."""
    found, folders = [], [root / folder for folder in FOLDERS]
    while folders:
        with os.scandir(folders.pop()) as entries:
            for entry in entries:
                if entry.is_dir():
                    if entry.name != "__pycache__":
                        folders.append(entry.path)
                else:
                    stat = entry.stat()
                    found.append((entry.path, stat.st_mtime_ns, stat.st_size))
    return tuple(sorted(found))


def refresh_modules() -> bool:
    """Dipanggil sebelum modul lain diimpor. Mengembalikan True bila ada yang dibuang."""
    global _last
    with _lock:
        current = fingerprint()
        if current == _last:
            return False
        stale = [
            name for name in sys.modules if name.partition(".")[0] in FOLDERS and name != __name__
        ]
        for name in stale:
            del sys.modules[name]
        if stale:
            st.cache_data.clear()
            st.cache_resource.clear()
        _last = current
        return bool(stale)
