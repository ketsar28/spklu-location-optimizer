# 10 · Keamanan

Aplikasi ini tidak punya akun, kata sandi, atau basis data, dan tidak menyimpan data pengunjung. Risiko yang tersisa: server dibuat kewalahan, isi berkas pengunjung disalahgunakan, dan celah pada paket.

## Perlindungan yang terpasang

| Lapisan | Perlindungan | Tempatnya |
|---|---|---|
| Jaringan | HTTPS wajib. Aplikasi hanya bisa dibuka lewat nginx, bukan langsung dari internet | `infra/compose.yaml`, certbot |
| Laju | Paling banyak 30 permintaan per detik dan 20 tab per alamat | `infra/nginx.conf` |
| Peramban | Hanya skrip dari situs ini yang boleh berjalan. Situs lain tidak bisa menaruhnya di dalam bingkai | `Content-Security-Policy` di `infra/nginx.conf` |
| Sambungan | Situs lain tidak bisa tersambung ke aplikasi atas nama pengunjung | `STREAMLIT_BROWSER_SERVER_ADDRESS` |
| Pintu bawaan Streamlit | Unggah berkas, statistik server, dan antarmuka program ditutup karena tidak dipakai | `infra/nginx.conf` |
| Container | Tanpa hak root, berkasnya tidak bisa diubah, paling banyak 1 CPU dan 768 MB | `infra/compose.yaml` |
| Masukan | Berkas paling besar 200 KB dan 2.000 baris, diperiksa di peramban dan di server | `spklu/candidates.py` |
| Tampilan | Teks dari pengunjung tidak pernah dibaca sebagai HTML, tautan, atau gambar | `escape` dan `polos` di `ui/tata_letak.py` |
| Unduhan | Nama yang diawali tanda rumus tidak dijalankan oleh Excel | `spklu/export.py` |
| Pesan galat | Pengunjung tidak melihat rincian kode. Rinciannya ada di log server | `.streamlit/config.toml` |
| Paket | Diperiksa terhadap daftar celah yang diketahui pada setiap push dan setiap Senin | `.github/workflows/uji.yml` |

## Kunci rahasia

- Riwayat git diperiksa pada 31 Desember 2026 dan tidak berisi kunci.
- VPS tidak menyimpan kunci apa pun. BigQuery hanya aktif bila rahasianya diisi, dan sebaiknya tidak diisi di aplikasi yang terbuka untuk umum karena setiap klik memakai kuota.
- Berikan akun layanan BigQuery hak baca saja, untuk satu dataset.

## Celah yang dikecualikan

| Celah | Paket | Mengapa tidak berpengaruh |
|---|---|---|
| CVE-2026-137940 | Pillow 13.0.0, ikut terpasang bersama Streamlit | Hanya mengenai aplikasi yang menghitung gambar TIFF kiriman pengunjung. Aplikasi ini tidak menerima gambar. Belum ada versi perbaikan per 31 Desember 2026 |

## Kebiasaan yang perlu dijaga

- Bila pekerjaan **Celah pada paket** gagal, naikkan versi paket yang disebut lalu rilis versi baru.
- Teks dari pengunjung yang masuk ke `st.html` harus lewat `escape`, dan yang masuk ke `st.error` atau `st.markdown` harus lewat `polos`.
- Layanan luar yang baru harus ditambahkan ke `Content-Security-Policy`, atau peramban akan menolaknya.
- REST API belum dibuka untuk umum. Kerjakan [pengamanan API](konteks/rencana/pengamanan-api.md) lebih dulu.
