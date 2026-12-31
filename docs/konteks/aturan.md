# Aturan

## Git

- Satu commit untuk satu hal, dengan pesan singkat berbahasa Indonesia, lalu push.
- Penulis commit adalah pemilik repo, tanpa baris penulis bersama atau tanda "dibuat dengan".
- Jangan menulis nama alat bantu pemrograman atau pembuatnya di kode, komentar, nama berkas, dokumentasi, maupun commit. Jangan membuat berkas aturan khusus satu alat. Aturan proyek cukup di folder ini.
- Dokumentasi diperbarui di setiap perubahan, pada push yang sama: `README.md`, dokumen terkait di `docs/`, dan `status.md`.
- Push ke `main` langsung merilis aplikasi, jadi jalankan semua tes lebih dulu.
- Jangan menaruh berkas sementara, unduhan mentah, atau berkas yang tidak dipakai di repo.

## Tampilan

- Ikon dipakai sesedikit mungkin. Utamakan kata yang jelas.
- Biru untuk yang sudah ada dan yang dipilih, oranye untuk kekurangan. Jangan dibalik.
- Rapi pada lebar 320 piksel ke atas, termasuk tablet dan HP yang dimiringkan, terang maupun gelap.
- Halaman tidak boleh terasa kaku, tetapi setiap gerakan harus punya arti dan berhenti bila pengguna mematikan animasi.
- Setiap tempat unggah bisa diklik, diseret ke mana saja di halaman, dan ditempel dengan Ctrl+V. Isinya bisa dilihat, diganti, dan dihapus.

## Tulisan

- Bahasa Indonesia yang wajar, singkat, dan mudah dipahami. Hindari istilah teknis di layar.
- Pesan kesalahan menyebut apa yang salah dan di baris mana.
- Setiap angka harus bisa ditelusuri asalnya. Jangan menulis klaim yang belum diukur.

## Kode

- Perhitungan ada di `spklu/` dan tidak mengimpor Streamlit atau FastAPI.
- Jumlah stasiun yang ada tidak boleh menjadi masukan model kebutuhan. Itu kesalahan model pertama.
- Data dari `spklu/data.py` dipakai bersama. Jangan diubah di tempat, buat salinannya.
- Jangan memakai pickle di aplikasi.
- Isi `riset/` adalah arsip penelitian dan tidak dipakai aplikasi.
- Tes tidak memanggil layanan luar.

## Data pengguna

- Daftar calon lokasi bisa menjadi rahasia bisnis. Jangan menyimpannya, mencatatnya di log, atau mengirimnya ke layanan luar.

## Cara bekerja

- Jalankan tes sebelum menyatakan selesai, dan sebutkan apa yang belum diuji.
- Tanyakan dulu untuk hal yang menghapus data, memakan biaya, atau membutuhkan akun pemilik. Selebihnya pilih yang wajar dan kerjakan.
