# Jumlah colokan per lokasi

## Tujuan

Setiap lokasi terpilih punya saran jumlah colokan, sehingga anggarannya langsung terlihat.

## Yang dilihat pengguna

Kolom **Colokan disarankan** di tabel urutan, batas paling banyak per lokasi di pengaturan, dan tombol yang membuka halaman Biaya dengan jumlah itu.

## Cara mengerjakan

1. Bagi kekurangan setiap wilayah ke lokasi terpilih terdekat. Setiap wilayah hanya dihitung sekali.
2. Batasi menurut pengaturan pengguna, lalu tulis sisa yang belum terpenuhi.
3. Tambahkan ke `Plan.sites`, ekspor, dan API.

## Batasan

Lokasi dengan kekurangan ribuan colokan, seperti San Francisco, tidak mungkin dipenuhi satu stasiun. Tampilkan sebagai "butuh beberapa stasiun".

## Syarat selesai

- [ ] Jumlah saran ditambah sisa sama dengan kekurangan yang terjangkau.
- [ ] Tes dengan soal kecil yang bisa dihitung tangan.
