# 01 · Fitur

## Beranda

Berbentuk permainan papan. Peta Amerika Serikat tersusun dari 1.154 petak segi enam.

- **Papan 3D.** Petak jatuh satu per satu, lalu tiang stasiun tumbuh dari 2010 sampai 2025. Papan bisa diputar atau dilempar dengan menggeser, petak terangkat saat disentuh, dan papan beriak sendiri bila didiamkan. Klik satu petak untuk menaruh bidak dan melihat kekurangannya. Tiga tombol membalik semua petak ke stasiun yang ada, kekurangannya, atau 50 lokasi terbaik.
- **Lima bidak, satu kota.** Pengunjung menaruh lima SPKLU di San Francisco, Los Angeles, New York, atau Chicago, lalu nilainya dibandingkan dengan jawaban terbaik. Ketuk petaknya atau seret bidak dari deretannya, dan ketuk bidak untuk mengambilnya lagi. Di HP, tahan jari untuk melihat jangkauannya, lalu lepas untuk menaruhnya. Bisa juga dimainkan dengan tombol panah dan Enter.
- **Seratus petak.** Penggeser untuk membandingkan rencana aplikasi dengan memilih kode pos paling ramai. Satu petak mewakili 1% kekurangan.
- **Empat kartu** menuju halaman lain. Gambarnya bergerak saat didekati kursor. Di HP keempatnya terangkat bergantian.

Tanpa WebGL, papan 3D diganti tulisan, dan tantangannya tetap bisa dimainkan. Bila pengguna mematikan animasi di perangkatnya, semuanya langsung tampil dalam keadaan akhir.

![Tantangan menaruh lima SPKLU](gambar/tantangan.webp)

## Rencana lokasi

| Pengaturan | Arti |
|---|---|
| Wilayah | Satu atau beberapa negara bagian. Kosong berarti seluruh Amerika Serikat |
| Jumlah lokasi baru | 1 sampai 200 |
| Jangkauan satu lokasi | 2 sampai 50 km, garis lurus |
| Yang dikejar | Kekurangan colokan, penduduk yang belum terlayani, atau penduduk tanpa pengisian cepat |
| Kenaikan kebutuhan | Untuk merencanakan beberapa tahun ke depan |
| Lokasi wajib dan yang dihindari | Kode pos dipisah koma |
| Calon lokasi sendiri | Unggah CSV, dan rencana hanya memilih dari daftar itu |

Hasilnya:

- Kesimpulan satu kalimat. Di HP, layar langsung menuju ke sini setelah "Hitung rencana" ditekan.
- Peta dengan pemutar. Lokasi muncul sesuai urutan pembangunan, dan penggesernya bisa ditarik.
- Grafik tambahan dari setiap lokasi, untuk melihat kapan lokasi baru tidak lagi berarti.
- Perbandingan dengan dua cara yang lebih sederhana.
- Tabel urutan, unduhan CSV, dan GeoJSON untuk QGIS atau Google My Maps.
- Alamat halaman menyimpan pengaturan, jadi rencana bisa dibagikan. Daftar calon sendiri tidak ikut tersimpan di alamat.

### Berkas calon lokasi

Baris pertama berisi judul kolom. Kolom `latitude` dan `longitude` wajib, `nama` boleh kosong. Pemisahnya boleh koma, titik koma, atau tab. Paling banyak 2.000 baris dan 200 KB.

```csv
nama,latitude,longitude
Presidio San Francisco,37.7989,-122.4662
Balai Kota Oakland,37.8053,-122.2726
```

Berkas bisa dipilih dengan klik, diseret ke mana saja di halaman, atau ditempel dengan Ctrl+V. Tabel dari Excel bisa langsung disalin dan ditempel. Isinya dibaca di server selama halaman terbuka dan tidak disimpan.

## Cek wilayah

Ketik kode pos atau klik peta. Yang ditampilkan:

- Kesimpulan satu kalimat: kurang berapa colokan, atau sudah cukup.
- Alasan perkiraannya. "3,2x" berarti ciri itu menaikkan kebutuhan 3,2 kali dibanding wilayah rata-rata.
- Simulasi bila penduduk, pekerja, atau mobil listriknya berubah.
- Stasiun terdekat dan lima wilayah dengan ciri paling mirip.

Radiusnya bisa diubah. Kebutuhan dan colokan selalu dijumlahkan dalam radius yang sama.

## Biaya

Isi jumlah colokan, tarif, keramaian, biaya bangun, dan hibah. Hasilnya modal, laba tahun pertama, nilai kini bersih, saldo per tahun, dan titik impas. Tabel di bawahnya menunjukkan lama balik modal untuk tarif dan keramaian yang berbeda. Rumusnya ada di [05 · Kelayakan](05-kelayakan.md).

## Stasiun

Saring menurut wilayah, jaringan, dan jenis pengisian. Pemutar menampilkan stasiun yang muncul dari tahun ke tahun. Stasiun yang berdekatan bisa dibagi menjadi 2 sampai 8 zona, misalnya untuk membagi wilayah kerja tim.

Bila kunci BigQuery dipasang, muncul bagian tambahan untuk mengambil ringkasan langsung dari tabel. Lihat [08 · Panduan operasional](08-panduan-operasional.md#bigquery-opsional).

## Tampilan

![Beranda, hasil rencana, dan cek wilayah di layar HP](gambar/hp.webp)

Di HP, setiap bagian dibagikan seperti kartu saat digulir, dan angka, grafik, serta peta baru bergerak setelah terlihat.

Menunya berupa rak petak di bawah layar, mudah dijangkau jempol di HP. Tema terang atau gelap mengikuti perangkat dan bisa diganti di menu titik tiga. Semua halaman menyesuaikan layar mulai lebar 320 piksel.
