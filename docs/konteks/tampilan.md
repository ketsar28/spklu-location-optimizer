# Tampilan

## Gagasan

Rambu jalan raya Amerika Serikat. Papan biru untuk layanan, oranye untuk pekerjaan jalan, aspal gelap dengan marka putih, dan huruf Overpass yang diturunkan dari huruf rambu.

## Warna

| Nama | Terang | Gelap | Arti |
|---|---|---|---|
| Biru | `#0b57c4` | `#4c8dff` | Stasiun yang ada, lokasi terpilih, tombol utama |
| Oranye | `#d9590b` | `#e8691c` | Kekurangan |
| Aspal | `#0a0f1a` | `#0a0f1a` | Menu, kepala halaman, dan Beranda |
| Latar | `#ffffff` | `#10151e` | Isi halaman |

Papan kesimpulan berwarna oranye memakai `#b94a06` supaya tulisan putihnya terbaca. Delapan warna zona ada di `ui/komponen/peta.js`. Zona selalu diberi nomor, karena warna saja tidak cukup untuk pengguna buta warna.

## Susunan

- Kepala halaman: judul, satu kalimat penjelasan, dan marka jalan yang bergerak.
- Halaman dengan banyak isian memakai dua kolom, isian di kiri. Di bawah 1000 piksel isian pindah ke atas.
- Kesimpulan satu kalimat selalu muncul sebelum angka dan grafik.
- Tabel lebar menandai kolom kurang penting dengan `tambahan`, dan kolom itu hilang di HP.

## Grafik

`chart(data, key)` di `ui/tata_letak.py`:

| `type` | Isian |
|---|---|
| `garis` | `labels`, `series` berisi `name`, `values`, `color`, lalu `format`, `unit`, `alt` |
| `batang` | `labels`, `values`, `name`, `format`, `unit`, `notes`, `alt`. Nilai negatif berwarna oranye |
| `mendatar` | `rows` berisi `label`, `value`, `text`. Dengan `dua: True`, garis tengah berarti 1 |

`format` boleh `persen`, `bulat`, atau `dolar`. Satu grafik satu sumbu. Nilai muncul saat disentuh.

## Gerakan

- Angka bergulir ke nilai barunya, grafik tumbuh sekali, dan lokasi turun ke peta sesuai urutan pembangunan.
- Tidak ada gerakan yang menghalangi membaca atau menekan tombol.
- Semua gerakan mati bila `prefers-reduced-motion` aktif.

## Bahasa

- "Colokan", bukan "port". "Kekurangan", bukan "gap". "Jangkauan", bukan "coverage".
- Judul memakai huruf besar hanya di awal kalimat.
- Angka memakai titik ribuan dan koma desimal, lewat `angka`, `persen`, dan `dolar`.
- Tombol berisi kata kerja: "Hitung rencana", "Unduh CSV".
