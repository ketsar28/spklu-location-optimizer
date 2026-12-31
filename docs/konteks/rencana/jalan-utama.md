# Jalan utama

## Tujuan

Pengisian cepat untuk perjalanan jauh ikut dihitung, bukan hanya kebutuhan warga setempat.

## Yang dilihat pengguna

Tujuan baru **Ruas jalan tanpa pengisian cepat** di Rencana lokasi, dan ruas yang kosong tampak di peta.

## Cara mengerjakan

1. Ambil ruas jalan dan lalu lintas harian dari Highway Performance Monitoring System.
2. Potong setiap ruas menjadi bagian 10 km. Nilainya kendaraan per hari dikali panjang.
3. Bagian tanpa pengisian cepat dalam 40 km menjadi nilai yang dikejar.
4. `coverage.py` bisa dipakai tanpa perubahan, karena hanya membutuhkan matriks jangkauan dan nilai.

## Batasan

Ukuran datanya besar. Sederhanakan garisnya dan simpan hanya jalan antarnegara bagian dan jalan utama.

## Syarat selesai

- [ ] Berkas tambahan di `data/` di bawah 5 MB.
- [ ] Hasilnya dibandingkan dengan peta koridor resmi untuk dua negara bagian.
