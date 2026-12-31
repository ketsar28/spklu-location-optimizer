# Data Indonesia

## Tujuan

Aplikasi bisa dipakai untuk merencanakan SPKLU di Indonesia.

## Yang dilihat pengguna

Pilihan negara di menu. Halaman Rencana, Cek, dan Biaya bekerja dengan kecamatan sebagai satuan wilayah, dan biaya dalam rupiah.

## Cara mengerjakan

1. Cari data terbuka: letak SPKLU, penduduk dan luas per kecamatan, batas wilayah, dan mobil listrik per provinsi.
2. Model Amerika tidak boleh langsung dipakai. Jumlah SPKLU Indonesia masih terlalu sedikit untuk melatih model, jadi mulai dari tujuan **Penduduk tanpa pengisian cepat** yang tidak membutuhkan model.
3. Pisahkan data per negara: `data/us/` dan `data/id/`, lalu jadikan negara sebagai bagian dari `Settings`.
4. Susun angka bawaan biaya dari tarif resmi PLN.

## Batasan

Tulis jelas bahwa hasilnya menurut penduduk dan jarak, bukan perkiraan kebutuhan colokan. Periksa izin pemakaian setiap sumber data.

## Syarat selesai

- [ ] Semua sumber dan izinnya tercatat di `docs/`.
- [ ] Hasil Amerika tidak berubah.
