# Status proyek

Diperbarui 31 Desember 2026.

## Yang sedang jalan

| Bagian | Keadaan |
|---|---|
| Aplikasi | https://spklu.ketsarali.my.id, versi 2.1.1 |
| Cadangan | https://spklu-location-optimizer.streamlit.app, mengikuti `main` |
| REST API | Selesai, belum dibuka untuk umum |
| Docker | Dibangun dan diperiksa GitHub Actions pada setiap push |
| Data | Stasiun per 18 September 2025 |
| Tes | 140 tes utama, 19 tes browser, dan 8 tes performa |

## Versi 2

- **Model baru** yang tidak lagi memakai jumlah stasiun untuk menebak jumlah stasiun.
- **Pencarian lokasi** untuk seluruh 33.643 kode pos dengan bukti jarak ke jawaban terbaik. Versi lama hanya melihat 1.000 kode pos teratas.
- **Letak kode pos** dipindah ke tempat penduduknya berkumpul.
- **Rencana lokasi**: wilayah, jumlah, jangkauan, tujuan, kenaikan kebutuhan, lokasi wajib, calon sendiri, dan tautan yang bisa dibagikan.
- **Cek wilayah**: klik peta, alasan, simulasi, stasiun terdekat, dan wilayah serupa.
- **Biaya**: balik modal, titik impas, dan perbandingan tarif.
- **Stasiun**: pemutar tahun, saringan, dan zona.
- **Beranda** tiga dimensi yang mengikuti gulir.
- **REST API**, Docker Compose, tes otomatis, dan halaman pengenalan dua bahasa.
- BigQuery menjadi opsional. Halaman tidak lagi menunggunya.

## Menunggu pemilik

- **Data terbaru:** daftar kunci gratis di NLR, lalu jalankan [langkah memperbarui data](../08-panduan-operasional.md#memperbarui-data).
- **Search Console:** daftarkan alamat baru dan kirim `sitemap.xml`. Lihat [panduan](../08-panduan-operasional.md#halaman-pengenalan-dan-mesin-pencari).
- **Uraian dan topik repo** di GitHub, bagian About.
- **Hugging Face:** salinan aplikasi di sana masih versi lama. Perbarui atau hapus.
- **BigQuery:** bila masih dipakai, periksa kuncinya di pengaturan rahasia Streamlit Cloud.
- **Lisensi kode:** belum dipilih.

## Berikutnya

Semua rencana dan urutannya ada di [rencana/](rencana/README.md).
