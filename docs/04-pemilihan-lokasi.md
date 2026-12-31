# 04 · Pemilihan lokasi

## Menghitung kekurangan

Orang juga mengisi daya di kode pos sebelah, jadi kebutuhan dan colokan dijumlahkan dalam radius yang dipilih.

```text
bagian kurang = 1 - colokan dalam radius / kebutuhan dalam radius     (paling kecil 0)
kekurangan    = kebutuhan kode pos x bagian kurang
```

Contoh: dalam 10 km wajar ada 100 colokan dan baru ada 60. Setiap kode pos di sana dianggap kurang 40%.

| Tujuan | Nilai yang dikejar |
|---|---|
| Kekurangan colokan terbesar | kekurangan |
| Penduduk yang belum terlayani | penduduk x bagian kurang |
| Penduduk tanpa pengisian cepat | penduduk yang tidak punya pengisian cepat dalam radius |

## Memilih kombinasinya

Setiap titik kode pos menjadi calon lokasi. Dengan jumlah lokasi terbatas, pilih yang menjangkau nilai terbesar, dan setiap wilayah hanya dihitung sekali. Soal ini dikenal sebagai *Maximal Covering Location Problem*.

1. Calon yang jangkauannya sudah termasuk dalam calon lain dibuang.
2. Jawaban awal disusun satu per satu, lalu diperbaiki dengan menukar lokasi.
3. Relaksasi Lagrange memberi batas atas, dan mencoret calon yang terbukti tidak mungkin ikut.
4. Sisanya diselesaikan sebagai program bilangan bulat dengan HiGHS.

Batas atas itulah yang menjadi bukti. Bila jawaban sama dengan batasnya, tidak ada kombinasi yang lebih baik. Bila waktunya habis, aplikasi menulis selisih paling jauh yang mungkin.

Urutan pembangunan dimulai dari lokasi yang paling banyak menambah.

## Hasil seluruh Amerika Serikat, 50 lokasi, 10 km

| Cara memilih | Kekurangan yang terjangkau |
|---|---|
| **Kombinasi terbaik** | **28,0%** |
| Kekurangan terbesar satu per satu | 18,1% |
| Kode pos paling ramai stasiun | 6,6% |

## Batasan

- Jarak garis lurus, belum mengikuti jalan.
- "Terjangkau" berarti wilayahnya dekat dengan lokasi baru. Jumlah colokan yang harus dibangun di sana belum ditentukan.
- Titiknya mewakili kode pos, bukan sebidang lahan.
