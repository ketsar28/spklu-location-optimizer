# 10 · Keamanan

Aplikasi ini tidak punya akun, kata sandi, atau basis data, dan tidak menyimpan data pengunjung. Risiko yang tersisa: server dibuat kewalahan, isi berkas pengunjung disalahgunakan, dan celah pada paket.

## Perlindungan yang terpasang

| Lapisan | Perlindungan | Tempatnya |
|---|---|---|
| Jaringan | HTTPS wajib. Aplikasi hanya bisa dibuka lewat nginx, bukan langsung dari internet | `infra/compose.yaml`, certbot |
| Laju | Paling banyak 30 permintaan per detik, 20 tab bersamaan, dan 30 tab baru per menit untuk satu alamat | `infra/nginx.conf` |
| Pintu masuk | Hanya alamat halaman yang dikenal yang sampai ke aplikasi. Percobaan seperti `/.env` atau `/wp-login.php` dijawab 404 oleh nginx | `infra/nginx.conf` |
| Kiriman lambat | Sambungan yang sengaja dilambatkan diputus setelah 15 detik | `infra/nginx.conf` |
| Perhitungan | Satu perhitungan dalam satu waktu. Satu alamat paling banyak memakai 90 detik dalam 5 menit, dan tidak bisa mendahului antrean pengunjung lain | `ui/antrean.py` |
| Peramban | Hanya skrip dari situs ini yang boleh berjalan. Situs lain tidak bisa menaruhnya di dalam bingkai | `Content-Security-Policy` di `infra/nginx.conf` |
| Sambungan | Situs lain tidak bisa tersambung ke aplikasi atas nama pengunjung | `STREAMLIT_BROWSER_SERVER_ADDRESS` |
| Pintu bawaan Streamlit | Unggah berkas, statistik server, dan antarmuka program ditutup karena tidak dipakai | `infra/nginx.conf` |
| Container | Tanpa hak root, berkasnya tidak bisa diubah, paling banyak 1 CPU dan 768 MB | `infra/compose.yaml` |
| Masukan | Berkas paling besar 200 KB dan 2.000 baris, diperiksa di peramban dan di server. Huruf tak terlihat dibuang dari nama | `spklu/candidates.py` |
| Kiriman buatan sendiri | Isi yang bentuknya salah diabaikan. Satu kiriman paling besar 2 MB | `ui/masukan.py`, `.streamlit/config.toml` |
| Tampilan | Teks dari pengunjung tidak pernah dibaca sebagai HTML, tautan, atau gambar | `escape` dan `polos` di `ui/tata_letak.py` |
| Unduhan | Nama yang diawali tanda rumus tidak dijalankan oleh Excel | `spklu/export.py` |
| Pesan galat | Pengunjung tidak melihat rincian kode. Rinciannya ada di log server | `.streamlit/config.toml` |
| Paket | Diperiksa terhadap daftar celah yang diketahui pada setiap push dan setiap Senin | `.github/workflows/uji.yml` |

## Yang sudah dicoba untuk membobolnya

Dicoba 2 Januari 2027 pada salinan di laptop yang memakai nginx dengan aturan yang sama. Bagian yang bisa diulang ada di `tests/unit/test_pertahanan.py`.

| Percobaan | Hasil |
|---|---|
| Alamat yang biasa dicari pemindai, dan `../` untuk mengambil berkas server | 404 atau 400. Tidak ada berkas yang keluar |
| Skrip di alamat halaman, nama berkas, dan isi berkas | Tampil sebagai teks biasa |
| Angka tak hingga, teks, atau daftar di tempat yang seharusnya titik peta | Diabaikan, halaman tetap jalan |
| Nilai penggeser dan isian di luar batas | Kembali ke nilai semula |
| Tersambung dari situs lain | Ditolak, kode 403 |
| Kiriman 3 MB dan kiriman acak | Sambungannya diputus |
| Sepuluh hitungan terberat sekaligus dari satu alamat | Empat ditolak, sisanya bergantian. Pengunjung lain menunggu satu hitungan |
| 45 sambungan baru berturut-turut | Mulai yang ke-36 dijawab 429 |

## Yang belum bisa ditahan

- **Serangan dari ribuan alamat sekaligus.** Batas per alamat tidak cukup untuk itu. Perlu layanan di depan server seperti Cloudflare.
- **Alamat cadangan di Streamlit Cloud** tidak memakai nginx, jadi batas per alamat tidak berlaku di sana. Perhitungannya tetap bergantian.

## Kunci rahasia

- Riwayat git diperiksa pada 31 Desember 2026 dan tidak berisi kunci.
- VPS tidak menyimpan kunci apa pun. BigQuery hanya aktif bila rahasianya diisi, dan sebaiknya tidak diisi di aplikasi yang terbuka untuk umum karena setiap klik memakai kuota.
- Berikan akun layanan BigQuery hak baca saja, untuk satu dataset.

## Celah yang dikecualikan

| Celah | Paket | Mengapa tidak berpengaruh |
|---|---|---|
| CVE-2026-137940 | Pillow 13.0.0, ikut terpasang bersama Streamlit | Hanya mengenai aplikasi yang menghitung gambar TIFF kiriman pengunjung. Aplikasi ini tidak menerima gambar. Belum ada versi perbaikan per 31 Desember 2026 |

## Kebiasaan yang perlu dijaga

- Halaman baru harus ditambahkan ke daftar `location` di `infra/nginx.conf`, atau pengunjung mendapat 404. Tes akan gagal bila terlupa.
- Nilai dari komponen peramban harus lewat `ui/masukan.py`. Perhitungan berat harus lewat `QUEUE` di `ui/data.py`.
- Bila pekerjaan **Celah pada paket** gagal, naikkan versi paket yang disebut lalu rilis versi baru.
- Teks dari pengunjung yang masuk ke `st.html` harus lewat `escape`, dan yang masuk ke `st.error` atau `st.markdown` harus lewat `polos`.
- Layanan luar yang baru harus ditambahkan ke `Content-Security-Policy`, atau peramban akan menolaknya.
- REST API belum dibuka untuk umum. Kerjakan [pengamanan API](konteks/rencana/pengamanan-api.md) lebih dulu.
