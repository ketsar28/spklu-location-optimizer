# 03 · Model kebutuhan

## Pertanyaannya

Berapa colokan umum yang wajar ada di sebuah kode pos, dilihat dari penduduk dan kegiatannya? Selisih antara jumlah wajar dan jumlah yang ada menjadi kekurangan.

## Kenapa model lama diganti

Model pertama menebak jumlah stasiun dari jumlah colokan dan jumlah stasiun baru di tempat yang sama. Jawabannya sudah ada di masukannya, sehingga R² 0,917 tampak tinggi tetapi tidak menjelaskan apa pun. Akibatnya, lokasi yang disarankan adalah tempat yang sudah paling ramai.

Model sekarang tidak pernah melihat jumlah stasiun sebagai masukan.

## Data

| Data | Sumber | Tahun |
|---|---|---|
| Stasiun, colokan, tanggal buka | AFDC | 18 September 2025 |
| Mobil listrik terdaftar per negara bagian | AFDC | terbaru saat diambil |
| Penduduk, pendidikan, hunian | American Community Survey 5 tahun | 2024 |
| Pekerja dan usaha per kode pos | ZIP Codes Business Patterns | 2022 |
| Luas dan letak kode pos | Census Gazetteer | 2024 |
| Titik tengah penduduk per tract | Census | 2020 |

**Letak kode pos memakai titik tengah penduduk.** Titik tengah wilayah yang luas sering jatuh di gurun atau hutan. Setelah dipindah ke tempat penduduknya, colokan yang berada lebih dari 10 km dari titik kode posnya turun dari 6,8% menjadi 2,5%.

## Bentuk model

Regresi Poisson dengan sembilan ciri: pekerja, usaha, penduduk, luas, bagian lulusan sarjana, bagian apartemen, mobil listrik per penduduk, serta pekerja dan penduduk dalam radius 10 km. Setiap ciri menjadi pengali, sehingga alasannya mudah ditampilkan.

## Ketepatan

Diuji dengan lima putaran. Seluruh kode pos dengan tiga angka awal yang sama selalu masuk kelompok yang sama, supaya tetangga dekat tidak membocorkan jawaban.

| Cara | Perbedaan yang dijelaskan | R² | Rata-rata meleset |
|---|---|---|---|
| Sebanding dengan penduduk | 43,5% | 0,171 | 6,9 colokan |
| **Regresi Poisson, dipakai** | **73,8%** | **0,553** | **4,8 colokan** |
| Gradient boosting | 75,3% | 0,571 | 4,6 colokan |

Boosting sedikit lebih tepat, tetapi alasannya lebih sulit dijelaskan dan butuh paket besar. Selisih 1,5 poin tidak sebanding.

## Uji dengan stasiun yang dibuka kemudian

Setelah 18 September 2025 dibuka 12.129 stasiun baru di 50 negara bagian. Bagian colokan barunya yang berada di 5% wilayah teratas:

| Urutan menurut | Bagian |
|---|---|
| Jumlah penduduk | 26,2% |
| Kebutuhan menurut model | 39,7% |
| Stasiun yang sudah ada | 39,8% |

Model setara dengan melihat stasiun yang ada, padahal tidak memakainya. California dikeluarkan dari uji ini karena datanya pada unduhan terbaru belum lengkap.

## Batasan

- "Wajar" mengikuti kebiasaan Amerika Serikat saat ini, bukan kebutuhan ideal.
- Kekurangan tidak meramalkan tempat pasar akan membangun. Stasiun baru cenderung muncul di tempat yang sudah ramai.
- Lalu lintas jalan tol dan perjalanan jauh belum dihitung.
- Mobil listrik hanya tersedia per negara bagian, sehingga perbedaan antarkota di satu negara bagian tidak terlihat.
- Untuk satu kode pos, angkanya bisa meleset beberapa colokan. Lebih tepat dipakai untuk membandingkan wilayah.

## Melatih ulang

```bash
python scripts/ambil_data.py      # mengunduh dan menyusun data
python scripts/latih_model.py     # menulis data/model.json dan laporannya
python scripts/buat_data_peta.py  # memperbarui peta dan angka di Beranda
```

Langkah lengkapnya ada di [08 · Panduan operasional](08-panduan-operasional.md#memperbarui-data).
