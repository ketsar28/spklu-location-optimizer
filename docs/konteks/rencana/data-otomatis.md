# Data otomatis

## Tujuan

Data stasiun diperbarui sebulan sekali tanpa dikerjakan manual.

## Yang dilihat pengguna

Tanggal data di halaman Cara kerja selalu baru.

## Cara mengerjakan

1. Pemilik menyimpan kunci sebagai rahasia `NLR_API_KEY` di GitHub.
2. Buat `.github/workflows/data.yml` dengan jadwal bulanan dan `workflow_dispatch`.
3. Jalankan `ambil_data.py --ulang`, `latih_model.py`, dan `buat_data_peta.py`, lalu semua tes.
4. Buka permintaan penggabungan yang memuat perbandingan jumlah stasiun dan ketepatan model. Jangan langsung ke `main`.

## Batasan

Bila jumlah stasiun turun lebih dari 5% atau ketepatan turun lebih dari 2 poin, alurnya berhenti dengan pesan yang jelas.

## Syarat selesai

- [ ] Alur bisa dijalankan manual dan terjadwal.
- [ ] Unduhan yang terpotong tidak pernah masuk ke repo.
- [ ] `docs/08-panduan-operasional.md` diperbarui.
