# Keahlian yang dibutuhkan

Bidang yang perlu dikuasai untuk tiap jenis pekerjaan, aturan khusus di proyek ini, dan rujukan resminya. Baca hanya bagian yang sesuai dengan pekerjaannya.

## 1. Aplikasi Streamlit

**Untuk:** halaman, isian, dan tema.

- Versi minimal 1.67. Selalu periksa dokumentasi versi yang terpasang.
- Setiap interaksi menjalankan ulang halaman. Perhitungan berat lewat `ui/data.py`, supaya ikut antrean dan hasilnya disimpan.
- Bagian yang sering digeser dibungkus `st.fragment`, seperti simulasi di Cek wilayah.
- Hindari `st.dataframe` dan `st.code`, karena keduanya memuat berkas besar. Pakai `table` dari `ui/tata_letak.py`.

Rujukan: https://docs.streamlit.io

## 2. Komponen peramban dan WebGL

**Untuk:** peta, grafik, dan Beranda.

- Memakai Custom Components v2: HTML, CSS, dan JavaScript biasa, tanpa proses build.
- Fungsi utama dipanggil ulang setiap halaman berjalan. Simpan keadaan di `WeakMap` dan bersihkan pada fungsi yang dikembalikan.
- Isi dari pengguna ditulis dengan `textContent`, bukan `innerHTML`.
- Animasi berhenti saat tidak terlihat, lihat `animateWhileVisible` di `dasar.js`.

Rujukan: https://docs.streamlit.io/develop/concepts/custom-components dan https://maplibre.org/maplibre-gl-js/docs

## 3. Optimasi lokasi

**Untuk:** aturan baru pada rencana.

- Soalnya *Maximal Covering Location Problem*. Setiap aturan baru harus dipatuhi keempat tahap di `coverage.py`, termasuk batas atasnya. Bila tidak, bukti "terbaik" menjadi salah.
- Uji dengan soal kecil yang semua kemungkinannya bisa dicoba.
- Tulis celahnya apa adanya bila waktunya habis.

Rujukan: https://highs.dev dan https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html

## 4. Model dan data

**Untuk:** melatih ulang dan menambah ciri.

- Pisahkan data uji menurut wilayah, bukan acak.
- Bandingkan dengan cara sederhana. Ciri baru dipakai bila ketepatannya jelas naik.
- Periksa kebocoran: apakah ciri itu bisa diketahui tanpa melihat stasiun?

Rujukan: https://scikit-learn.org/stable/modules/cross_validation.html dan https://afdc.energy.gov/data_download

## 5. REST API

**Untuk:** alamat baru dan sambungan dengan sistem lain.

- Bentuk masukan memakai Pydantic, mewarisi `Strict`, dan menolak kolom tak dikenal.
- Alamat diawali `/v1`. Perubahan yang merusak pemakai lama masuk ke `/v2`.

Rujukan: https://fastapi.tiangolo.com

## 6. Pengujian

**Untuk:** semua perubahan. Ikuti [07 · Pengujian](../07-pengujian.md).

## 7. Tampilan dan tulisan

**Untuk:** semua yang terlihat pengguna. Ikuti [tampilan.md](tampilan.md).

## 8. Rilis

**Untuk:** Streamlit Cloud, Docker, dan GitHub Actions. Ikuti [08 · Panduan operasional](../08-panduan-operasional.md).
