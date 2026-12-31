# Resep pekerjaan

Langkah untuk pekerjaan yang berulang. Semua resep berakhir dengan daftar **Selesai** di bagian bawah.

## Menyiapkan komputer

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements-dev.txt
streamlit run spklu_app.py        # http://localhost:8501
```

## Menambah halaman

1. Buat `app_pages/nama.py`. Mulai dengan `page_header(judul, penjelasan, petak)` dari `ui/tata_letak.py`.
2. Daftarkan di `spklu_app.py` dengan `st.Page` dan `url_path`.
3. Tambahkan ke tes `test_semua_halaman_terbuka_tanpa_galat` dan ke `PAGES` di tes browser.
4. Tambahkan ke [01 · Fitur](../01-fitur.md) dan tabel di README.

## Menambah ciri model

1. Tambahkan sumbernya di `scripts/ambil_data.py` dan kolomnya di `areas()`.
2. Tambahkan ke `features` dan salah satu kelompok di `GROUPS` pada `spklu/demand.py`.
3. Jalankan `scripts/latih_model.py` dan bandingkan ketepatannya. Batalkan bila tidak naik.
4. Jalankan `python -m scripts.buat_data_peta`, lalu perbarui angka di README, [03](../03-model-kebutuhan.md), [04](../04-pemilihan-lokasi.md), dan [pengetahuan](pengetahuan.md).

## Menambah tujuan rencana

1. Tambahkan nama dan penjelasannya di `GOALS`, dan nilainya di `unmet` pada `spklu/planning.py`.
2. Tambahkan ke `PlanRequest.goal` di `api/schemas.py`.
3. Periksa kalimat hasilnya di `app_pages/rencana.py`.
4. Perbarui [04 · Pemilihan lokasi](../04-pemilihan-lokasi.md) dan [06 · REST API](../06-api.md).

## Menambah alamat API

1. Tulis bentuk masukan dan jawabannya di `api/schemas.py`. Masukan mewarisi `Strict`.
2. Tulis alamatnya di `api/main.py` dan panggil fungsi dari `spklu/`.
3. Uji jawaban benar, masukan salah, dan kolom tak dikenal di `tests/api/test_api.py`.

## Menambah komponen beranimasi

1. Buat `nama.html`, `nama.css`, dan `nama.js` di `ui/komponen/`, lalu daftarkan dengan `component("nama")`.
2. Pakai `animateWhileVisible` supaya animasinya berhenti saat tidak terlihat.
3. Sediakan tampilan diam yang lengkap untuk pengguna yang mematikan animasi.
4. Bersihkan semua pendengar kejadian saat komponen dilepas.

## Memperbaiki bug

1. Ulangi masalahnya dan cari sebabnya.
2. Tulis tes yang gagal karena bug itu.
3. Perbaiki sampai tes lolos, lalu jalankan semua tes.
4. Bila sebabnya tidak jelas dari kode, catat di bagian jebakan pada [kode.md](kode.md).

## Selesai

- [ ] `ruff check .`, `ruff format --check .`, dan `pytest` lolos.
- [ ] `pytest -m browser` lolos bila tampilan berubah.
- [ ] Dilihat langsung pada lebar 320 dan 1440 piksel, terang dan gelap.
- [ ] README, dokumen terkait, dan `status.md` diperbarui.
- [ ] Satu commit untuk satu hal, lalu push.
- [ ] Aplikasi di alamat produksi dibuka dan diperiksa.
