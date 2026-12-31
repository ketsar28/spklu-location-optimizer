# 09 · Teknologi

## Paket

| Paket | Kegunaan | Alasan |
|---|---|---|
| Streamlit | Aplikasi web | Sudah dipakai sejak awal dan gratis untuk dirilis |
| NumPy, pandas, PyArrow | Mengolah data | Parquet kecil dan cepat dibaca |
| SciPy | Jarak, zona, dan program bilangan bulat | HiGHS sudah termasuk, jadi tidak perlu solver terpisah |
| FastAPI, Uvicorn | REST API | Pemeriksaan masukan dan dokumentasi otomatis |
| google-cloud-bigquery | Ringkasan opsional | Baru dimuat saat dipakai |

Hanya untuk pengembangan: pytest, Playwright, Ruff, scikit-learn (melatih dan membandingkan model), pyshp (membaca garis batas).

## Di peramban

| Bagian | Teknologi |
|---|---|
| Peta | MapLibre GL JS 5, disimpan di `static/` |
| Titik di peta | WebGL langsung |
| Papan 3D di Beranda | WebGL 2, satu perintah gambar untuk semua petak |
| Tantangan lima lokasi | Canvas 2D |
| Grafik | SVG buatan sendiri di `ui/komponen/grafik.js` |
| Huruf | Overpass, turunan huruf rambu jalan Amerika, lisensi OFL |

## Layanan luar

| Layanan | Dipakai untuk | Bila mati |
|---|---|---|
| CARTO dan OpenStreetMap | Gambar dasar peta | Peta polos, titik tetap tampil |
| VPS dengan Docker dan nginx | Menjalankan aplikasi utama | Pakai cadangan di Streamlit Cloud |
| Streamlit Community Cloud | Cadangan gratis | Aplikasi utama tidak terpengaruh |
| GitHub Actions dan GHCR | Menguji, membuat, dan menyimpan image | Versi yang terpasang tetap berjalan |
| AFDC dan Census Bureau | Memperbarui data, hanya lewat skrip | Data lama tetap dipakai |

Pengunjung tidak mengirim data ke layanan lain selain permintaan gambar peta.
