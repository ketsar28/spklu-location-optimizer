# Status proyek

Diperbarui 2 Januari 2027.

## Yang sedang jalan

| Bagian | Keadaan |
|---|---|
| Aplikasi | https://spklu.ketsarali.my.id, versi 2.5.1 |
| Cadangan | https://spklu-location-optimizer.streamlit.app, mengikuti `main` |
| REST API | Selesai, belum dibuka untuk umum |
| Docker | Dibangun dan diperiksa GitHub Actions pada setiap push |
| Data | Stasiun per 18 September 2025 |
| Tes | 192 tes utama, 31 tes browser, dan 8 tes performa |

## Versi 2.5

- **Pintu masuk dipersempit.** nginx hanya meneruskan halaman yang dikenal, dengan halaman "tidak ada" sendiri.
- **Antrean yang adil.** Perhitungan di semua halaman bergantian, dengan jatah per alamat. Sebelumnya Cek wilayah dan Stasiun belum ikut antre.
- **2.5.1:** giliran diserahkan langsung ke penunggu terdepan, supaya tidak bisa diserobot.
- **Isi dari komponen peramban diperiksa** sebelum dipakai.

## Versi 2.4

- **HP mendapat gerakan yang sama.** Angka, grafik, dan pemutar peta menunggu sampai terlihat. Yang tadinya butuh kursor sekarang bergerak bergantian sendiri.
- **Bidak tantangan** bisa diseret dengan jari, dan jangkauannya tampil sebelum dilepas.
- **Papan 3D** bisa dilempar, beriak sendiri, dan seluruhnya muat di layar HP.
- **Rencana lokasi** mendatangkan hasilnya ke layar setelah dihitung.
- **2.4.1:** sentuhan di papan dihitung saat jari diangkat. Sebelumnya menunggu "klik", yang di HP lambat bisa terlambat beberapa detik.
- Tombol titik tiga tidak lagi menutupi isi, isian lebih rapat, dan semua kolom tabel tarif muat di HP.

## Versi 2.3

- **Susunan baru** di semua halaman: menu berupa rak petak di bawah layar, judul di tengah, pengaturan mendatar, dan isi dalam kotak-kotak.
- **Judul tabel** penuh sampai tepi kanan.
- **Rencana besar** berhenti sekitar 10 detik. Sebelumnya bisa sampai satu menit dan menahan pengunjung lain.

## Versi 2.2

- **Tampilan baru** berbentuk permainan papan, supaya tidak mirip NYC Route Planner.
- **Papan 3D** dengan 1.154 petak yang bisa diputar, disentuh, dan dibalik.
- **Tantangan lima lokasi** di empat kota, dinilai terhadap jawaban terbaik yang terbukti.
- Kepala halaman, tombol, kesimpulan, dan halaman pengenalan memakai gaya yang sama.
- **2.2.1:** alamat cadangan tidak lagi galat setelah push. Modul lama dibuang otomatis.

## Versi 2.1

- Aplikasi pindah ke VPS dengan alamat sendiri. Streamlit Cloud menjadi cadangan.
- Perlindungan keamanan di [10 · Keamanan](../10-keamanan.md).

## Versi 2

- **Model baru** yang tidak lagi memakai jumlah stasiun untuk menebak jumlah stasiun.
- **Pencarian lokasi** untuk seluruh 33.643 kode pos dengan bukti jarak ke jawaban terbaik. Versi lama hanya melihat 1.000 kode pos teratas.
- **Letak kode pos** dipindah ke tempat penduduknya berkumpul.
- **Rencana lokasi**: wilayah, jumlah, jangkauan, tujuan, kenaikan kebutuhan, lokasi wajib, calon sendiri, dan tautan yang bisa dibagikan.
- **Cek wilayah**: klik peta, alasan, simulasi, stasiun terdekat, dan wilayah serupa.
- **Biaya**: balik modal, titik impas, dan perbandingan tarif.
- **Stasiun**: pemutar tahun, saringan, dan zona.
- **REST API**, Docker Compose, tes otomatis, dan halaman pengenalan dua bahasa.
- BigQuery menjadi opsional. Halaman tidak lagi menunggunya.

## Menunggu pemilik

- **Data terbaru:** daftar kunci gratis di NLR, lalu jalankan [langkah memperbarui data](../08-panduan-operasional.md#memperbarui-data).
- **Search Console:** daftarkan alamat baru dan kirim `sitemap.xml`. Lihat [panduan](../08-panduan-operasional.md#halaman-pengenalan-dan-mesin-pencari).
- **Uraian, alamat situs, dan topik repo** di GitHub, bagian About. Ketiganya masih kosong.
- **Hugging Face:** salinan aplikasi di sana masih versi lama. Perbarui atau hapus.
- **BigQuery:** bila masih dipakai, periksa kuncinya di pengaturan rahasia Streamlit Cloud.
- **Lisensi kode:** belum dipilih.
- **HP sungguhan:** gerakan dan sentuhan baru dicoba di Chrome berukuran HP. Cek sekali di Android dan iPhone.

## Berikutnya

Semua rencana dan urutannya ada di [rencana/](rencana/README.md).
