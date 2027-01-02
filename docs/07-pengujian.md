# 07 · Pengujian

```bash
pip install -r requirements-dev.txt
pytest                    # unit, API, dan halaman
pytest -m browser -n 2    # di Google Chrome
pytest -m performa -s     # kecepatan
ruff check . && ruff format --check .
```

| Jenis | Folder | Yang diperiksa |
|---|---|---|
| Unit | `tests/unit` | Jarak, model, pemilihan lokasi, biaya, pembacaan berkas, halaman pengenalan, kiriman rusak, dan antrean saat dibanjiri |
| API | `tests/api` | Jawaban benar, masukan salah, dan kolom tak dikenal |
| Halaman | `tests/ui` | Setiap halaman terbuka, isian mengubah hasil, tautan rusak tetap aman |
| Browser | `tests/browser` | Enam ukuran layar dari 320 piksel, tema gelap, tanpa animasi, unggah, peta, rak menu di tiga ukuran layar, judul tabel, gerakan jari di HP, dan tantangan yang dimainkan sampai nilai 100% |
| Performa | `tests/performa` | Waktu menyusun rencana, API dengan 20 pengguna, ukuran unduhan |

Total 231 tes: 192 tes utama, 31 tes browser, dan 8 tes performa. GitHub Actions menjalankan semuanya pada setiap push, dan membangun Docker Compose.

Pemilihan lokasi juga dicocokkan dengan pencarian semua kemungkinan pada soal kecil, supaya jawabannya pasti benar.

## Hasil ukur kecepatan

Diukur 31 Desember 2026 di satu laptop Windows. API berjalan dengan satu proses.

| Menyusun rencana | Waktu | Selisih dari yang terbaik |
|---|---|---|
| California, 30 lokasi | 0,2 detik | 0% |
| Seluruh AS, 50 lokasi | 1,3 detik | 0% |
| Seluruh AS, 200 lokasi | 12,3 detik | paling jauh 0,39% |
| Seluruh AS, 100 lokasi radius 20 km | 12,4 detik | paling jauh 0,51% |

Dua baris terakhir diukur saat laptopnya sibuk. Rencana sebesar itu berhenti mencari setelah sekitar 10 detik. Sebelum versi 2.3, langkah terakhirnya bisa berjalan 35 sampai 55 detik tanpa memperbaiki jawaban.

| API, 20 pengguna bersamaan | Per detik | Tengah | 95% selesai dalam |
|---|---|---|---|
| Kelayakan | 464 | 35 ms | 76 ms |
| Cek wilayah | 80 | 246 ms | 308 ms |
| Ringkasan stasiun | 79 | 244 ms | 311 ms |
| Rencana Nevada, 10 lokasi | 8 | 2,4 detik | 2,4 detik |

Data papan dan tantangan di Beranda berukuran 166 KB sebelum dimampatkan. Aplikasi yang sudah tayang belum diuji dengan banyak pengunjung.

## Yang belum diuji

- BigQuery dengan kunci sungguhan. Tesnya memakai pengganti.
- HP sungguhan. Ukuran layar HP diuji di Chrome.
- Safari dan Firefox.
