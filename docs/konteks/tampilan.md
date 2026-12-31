# Tampilan

## Gagasan

Permainan papan di atas meja hijau. Wilayah menjadi petak segi enam, lokasi menjadi bidak, dan halaman lain menjadi kartu. Hijaunya diambil dari rambu petunjuk jalan raya Amerika Serikat, dan hurufnya Overpass yang diturunkan dari huruf rambu.

Konsep ini sengaja dibuat berbeda dari proyek lain milik pemilik repo. Jangan kembali ke latar malam dengan titik cahaya atau cerita yang mengikuti gulir, karena itu sudah dipakai NYC Route Planner.

## Warna

| Nama | Terang | Gelap | Arti |
|---|---|---|---|
| Biru | `#0b57c4` | `#4c8dff` | Stasiun yang ada, lokasi terpilih, tombol utama |
| Oranye | `#d9590b` | `#e8691c` | Kekurangan |
| Meja | `#0a6448` | `#0a6448` | Menu, kepala halaman, dan Beranda |
| Kuning | `#ffcc29` | `#ffcc29` | Bidak pengunjung dan tombol utama di Beranda |
| Latar | `#ffffff` | `#10151e` | Isi halaman |

Di papan, biru dan oranye sedikit lebih terang supaya jelas di atas hijau. Papan kesimpulan berwarna oranye memakai `#b94a06` supaya tulisan putihnya terbaca. Delapan warna zona ada di `ui/komponen/peta.js`. Zona selalu diberi nomor, karena warna saja tidak cukup untuk pengguna buta warna.

## Susunan

- Kepala halaman: judul, satu kalimat penjelasan, dan tiga baris petak hias. Polanya diisi di `page_header`, satu huruf untuk satu petak.
- Tombol utama dan kesimpulan punya sisi tebal seperti kepingan papan. Tombol turun saat ditekan.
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

- Setiap petak punya waktunya sendiri: jatuh, terangkat, dan berbalik berurutan dari titik yang disentuh.
- Angka bergulir ke nilai barunya, grafik tumbuh sekali, dan lokasi turun ke peta sesuai urutan pembangunan.
- Tidak ada gerakan yang menghalangi membaca atau menekan tombol.
- Semua gerakan mati bila `prefers-reduced-motion` aktif.

## Bahasa

- "Colokan", bukan "port". "Kekurangan", bukan "gap". "Jangkauan", bukan "coverage".
- Judul memakai huruf besar hanya di awal kalimat.
- Angka memakai titik ribuan dan koma desimal, lewat `angka`, `persen`, dan `dolar`.
- Tombol berisi kata kerja: "Hitung rencana", "Unduh CSV".
