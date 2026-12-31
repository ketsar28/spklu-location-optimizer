# Simpan dan bandingkan rencana

## Tujuan

Pengguna bisa melihat dua pilihan berdampingan, misalnya 30 lokasi dengan radius 10 km melawan 50 lokasi dengan radius 5 km.

## Yang dilihat pengguna

Tombol **Simpan untuk dibandingkan** di Rencana lokasi. Setelah dua tersimpan, muncul grafik dengan dua garis dan tabel lokasi yang sama dan yang berbeda.

## Cara mengerjakan

1. Simpan `Settings` di `st.session_state`, paling banyak empat.
2. Hitung ulang lewat `ui/data.py`. Hasilnya biasanya masih tersimpan.
3. Pakai `chart` bertipe `garis` dengan beberapa `series`. Legenda sudah didukung.

## Batasan

Persentase hanya bisa dibandingkan bila wilayah dan tujuannya sama. Bila berbeda, tampilkan angkanya dan jelaskan alasannya.

## Syarat selesai

- [ ] Rencana bisa dihapus dari perbandingan.
- [ ] Rapi pada lebar 320 piksel.
