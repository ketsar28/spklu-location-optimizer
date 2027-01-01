# Tampilan

## Gagasan

Permainan papan di atas meja hijau. Wilayah menjadi petak segi enam, lokasi menjadi bidak, dan halaman lain menjadi kartu. Hijaunya diambil dari rambu petunjuk jalan raya Amerika Serikat, dan hurufnya Overpass yang diturunkan dari huruf rambu.

Konsep ini sengaja dibuat berbeda dari proyek lain milik pemilik repo. Jangan kembali ke latar malam dengan titik cahaya atau cerita yang mengikuti gulir, karena itu sudah dipakai NYC Route Planner.

## Warna

| Nama | Terang | Gelap | Arti |
|---|---|---|---|
| Biru | `#0b57c4` | `#4c8dff` | Stasiun yang ada, lokasi terpilih, tombol utama |
| Oranye | `#d9590b` | `#e8691c` | Kekurangan |
| Meja | `#0a6448` | `#0a6448` | Kepala halaman dan Beranda. Rak menu memakai `#06402f` |
| Kuning | `#ffcc29` | `#ffcc29` | Bidak pengunjung, petak ajakan, dan menu yang aktif |
| Latar | `#e4f0e8` | `#0b1713` | Halaman |
| Kotak | `#ffffff` | `#13251e` | Setiap bagian halaman |

Di papan, biru dan oranye sedikit lebih terang supaya jelas di atas hijau. Papan kesimpulan berwarna oranye memakai `#b94a06` supaya tulisan putihnya terbaca. Delapan warna zona ada di `ui/komponen/peta.js`. Zona selalu diberi nomor, karena warna saja tidak cukup untuk pengguna buta warna.

## Susunan

Susunannya sengaja berbeda dari NYC Route Planner: menunya di bawah, judulnya di tengah, dan pengaturannya mendatar.

- **Menu:** rak petak di bawah layar, dibuat `rack` di `ui/tata_letak.py`. Bentuknya sama di laptop dan HP. Petak halaman yang dibuka kuning dan terangkat. Halaman baru di `PAGES` otomatis masuk ke rak.
- **Beranda:** papan di tengah meja, judul di atasnya, dua petak ajakan di kanan, dan satu kartu kendali di bawah.
- **Kepala halaman:** meja membulat, judul di tengah, petak hias di kiri dan kanannya. Polanya diisi di `page_header`, satu huruf untuk satu petak.
- **Isi:** setiap bagian memakai `card(nama)`. Pengaturan menjadi satu deret di atas, lalu peta besar berdampingan dengan kesimpulan dan angka utamanya.
- Kolom yang bersebelahan dibungkus wadah berkunci `tata...` supaya sama tinggi. Di bawah 1000 piksel kotaknya bertumpuk, dengan kesimpulan lebih dulu.
- **Tabel:** warna judulnya dipasang juga di bingkai luar, supaya jalur penggulir tidak tampak terpotong.
- Tombol utama dan kesimpulan punya sisi tebal seperti kepingan papan. Tombol turun saat ditekan.
- Kesimpulan satu kalimat selalu muncul sebelum angka dan grafik.
- Tabel lebar menandai kolom kurang penting dengan `tambahan`, dan kolom itu hilang di HP.
- Sisakan ruang 7 rem di bawah halaman supaya isi terakhir tidak tertutup rak.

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
- Gerakan sekali jalan memakai `whenSeen` di `dasar.js`, supaya tidak habis sebelum digulir sampai ke sana.
- Setiap gerakan yang muncul karena kursor harus punya padanan di layar sentuh: bergantian sendiri lewat `takeTurns` di `beranda.js`, atau mengikuti jari.
- Sentuhan di kanvas ditangani lewat `onPick` di `dasar.js`, bukan `click`. Setelah jari ditahan, `click` di HP bisa terlambat atau tidak datang.
- Kotak yang masih di bawah layar dibagikan mengikuti guliran (`animation-timeline: view()`). Peramban lama memakai gerakan masuk biasa.
- Papan memakai `touch-action: pan-y`, jadi geseran ke samping milik papan dan geseran tegak tetap menggulir halaman.
- Tidak ada gerakan yang menghalangi membaca atau menekan tombol.
- Semua gerakan mati bila `prefers-reduced-motion` aktif.

## Bahasa

- "Colokan", bukan "port". "Kekurangan", bukan "gap". "Jangkauan", bukan "coverage".
- Judul memakai huruf besar hanya di awal kalimat.
- Angka memakai titik ribuan dan koma desimal, lewat `angka`, `persen`, dan `dolar`.
- Tombol berisi kata kerja: "Hitung rencana", "Unduh CSV".
