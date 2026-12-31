"""Modul lama harus diganti saat berkasnya berubah, dan dibiarkan bila tidak."""

import os
import sys
import time

from ui import muat_ulang


def test_modul_lama_dibuang_hanya_saat_berkas_berubah(monkeypatch):
    saved = {n: m for n, m in sys.modules.items() if n.partition(".")[0] in muat_ulang.FOLDERS}
    monkeypatch.setattr(muat_ulang, "_last", None)
    monkeypatch.setattr(muat_ulang, "fingerprint", lambda: ("versi", 1))
    try:
        import spklu.geo as old

        assert muat_ulang.refresh_modules()
        assert "spklu.geo" not in sys.modules
        assert sys.modules["ui.muat_ulang"] is muat_ulang

        import spklu.geo  # noqa: F401

        fresh = sys.modules["spklu.geo"]
        assert fresh is not old
        assert not muat_ulang.refresh_modules()
        assert sys.modules["spklu.geo"] is fresh

        monkeypatch.setattr(muat_ulang, "fingerprint", lambda: ("versi", 2))
        assert muat_ulang.refresh_modules()
        assert "spklu.geo" not in sys.modules
    finally:
        for name in [n for n in sys.modules if n.partition(".")[0] in muat_ulang.FOLDERS]:
            del sys.modules[name]
        sys.modules.update(saved)
        for name, module in saved.items():
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(saved[parent], child, module)


def test_sidik_berkas_berubah_saat_isi_diganti(tmp_path):
    for folder in muat_ulang.FOLDERS:
        (tmp_path / folder).mkdir()
    script = tmp_path / "ui" / "papan.js"
    script.write_text("satu")
    before = muat_ulang.fingerprint(tmp_path)
    assert muat_ulang.fingerprint(tmp_path) == before
    script.write_text("dua!")
    os.utime(script, (time.time() + 5, time.time() + 5))
    assert muat_ulang.fingerprint(tmp_path) != before


def test_pemeriksaan_berkas_ringan():
    start = time.perf_counter()
    for _ in range(10):
        muat_ulang.fingerprint()
    assert (time.perf_counter() - start) / 10 < 0.1
