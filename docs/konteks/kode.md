# Peta kode

Susunan folder ada di [02 · Arsitektur](../02-arsitektur.md). Berkas ini berisi hal yang tidak langsung terlihat dari kode.

## Pintu masuk perhitungan

| Fungsi | Hasil |
|---|---|
| `planning.make_plan(Settings(...))` | `Plan` berisi `sites`, `reached`, `total`, `gap`, `simple`, `busiest` |
| `planning.base_table()` | Satu baris per kode pos beserta `need` dan `ports` |
| `planning.supply(radius)` | `need_near`, `ports_near`, `fast_near` |
| `planning.unmet(radius, growth)` | Nilai untuk ketiga tujuan |
| `planning.find_area(kode)` | Satu baris wilayah |
| `demand.what_if(...)` | Kebutuhan setelah cirinya diubah |
| `costs.evaluate(Assumptions(...))` | `Outcome` |
| `network.pick`, `growth`, `zones` | Stasiun yang tersaring, per tahun, dan per zona |

Masukan yang salah memunculkan `SpkluError` dengan pesan siap tampil.

## Komponen peramban

`component("nama")` di `ui/komponen/__init__.py` membaca `nama.html`, `nama.css`, dan `nama.js`. Isi `dasar.js` selalu disertakan di depannya. Berkas lain bisa ditambahkan lewat `parts`, seperti `papan.js` dan `tantangan.js` untuk Beranda.

| Komponen | Isi `data` |
|---|---|
| `peta` | `mode`: `rencana`, `cek`, atau `stasiun`. Dibuat oleh `ui/peta.py` |
| `grafik` | `type`: `garis`, `batang`, atau `mendatar`. Lihat [tampilan.md](tampilan.md#grafik) |
| `angka` | `items` berisi `label`, `value` atau `text`, `note`, `tone`, `before`, `after`, `digits` |
| `unggah` | `title`. Mengirim `loaded` berisi `name` dan `text` |
| `beranda` | Tanpa data. Mengirim `buka` berisi nama halaman |

## Berkas peta

`static/*.bin` dibuat oleh `scripts/buat_data_peta.py` dan dibaca `peta.js`. Urutan `wilayah.bin` harus sama dengan `areas()`. Setiap kali `data/` berubah, skrip itu wajib dijalankan lagi. Skrip yang sama menulis `beranda.json` dan `tantangan.json` memakai `scripts/buat_papan.py`.

## Jebakan

- **Isi komponen ada di shadow DOM.** Pencari elemen Playwright menembusnya, tetapi `document.querySelector` tidak.
- **Berkas komponen dibaca saat server menyala.** Setelah mengubah CSS atau JavaScript, nyalakan ulang Streamlit.
- **Berkas `.js` di `static/` dikirim sebagai teks.** Karena itu MapLibre dipasang lewat blob di `peta.js`.
- **`st.html` membuang `<svg>` dan skrip.** Gambar buatan sendiri harus lewat komponen.
- **Variabel warna `--st-*` hanya ada di dalam komponen.** Di `ui/gaya.css` pakai `light-dark()`.
- **Baris atas bawaan tidak ikut tergulir.** Yang dipakai hanya menu titik tiganya. Nama aplikasi digambar sendiri di pojok meja.
- **`st.html` membuang SVG yang ditulis langsung.** Pakai `<img src="app/static/...">`.
- **Waktu di bingkai animasi pertama bisa lebih kecil dari `performance.now()`.** Batasi selisihnya dengan 0.
- **Calon lokasi di tempat yang sudah cukup tidak akan terpilih.** Bila semua calon begitu, muncul pesan "sudah cukup".
- **`streamlit.testing` tidak menjalankan JavaScript.** Yang bisa diperiksa hanya data yang dikirim ke komponen.
- **Permintaan 404 ke `/<halaman>/_stcore/`** berasal dari Streamlit saat membuka alamat halaman langsung, dan tidak berbahaya.
