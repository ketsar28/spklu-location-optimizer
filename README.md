# SPKLU Optimizer

Aplikasi web untuk memilih lokasi stasiun pengisian kendaraan listrik umum (SPKLU) di Amerika Serikat. Aplikasi mencari wilayah yang masih kekurangan colokan, memilih lokasi baru yang menjangkau paling banyak, lalu menghitung kapan modalnya kembali.

**Buka aplikasinya: https://spklu.ketsarali.my.id**

![Beranda berupa papan permainan dari petak segi enam berbentuk Amerika Serikat](docs/gambar/beranda.webp)

## Yang bisa dilakukan

| Halaman | Kegunaan |
|---|---|
| **Beranda** | Papan 3D yang bisa diputar dan disentuh, dan tantangan menaruh lima SPKLU melawan jawaban terbaik |
| **Rencana lokasi** | Memilih 1 sampai 200 lokasi sekaligus, per negara bagian atau seluruh negeri, lengkap dengan urutan pembangunannya. Bisa memakai daftar calon lokasi sendiri |
| **Cek wilayah** | Klik peta atau ketik kode pos untuk melihat jumlah colokan yang wajar, yang sudah ada, dan alasannya |
| **Biaya** | Menghitung modal, laba, lama balik modal, dan seberapa ramai stasiun harus dipakai |
| **Stasiun** | Melihat 76.618 stasiun umum yang ada, memutar pertumbuhannya sejak 2010, dan membaginya menjadi zona |
| **Cara kerja** | Asal angka, tingkat ketepatan, dan batasannya |

![Tantangan menaruh lima SPKLU di San Francisco](docs/gambar/tantangan.webp)

![Rencana 30 lokasi di California](docs/gambar/rencana.webp)

## Di HP

Semua halaman menyesuaikan layar mulai lebar 320 piksel, dan gerakannya dibuat untuk jari, bukan hanya kursor.

![Beranda, hasil rencana, dan cek wilayah di layar HP](docs/gambar/hp.webp)

- Papan 3D bisa diputar dan dilempar, dan bidak tantangan bisa diseret ke petaknya.
- Angka, grafik, dan peta baru bergerak setelah terlihat di layar.
- Setelah "Hitung rencana" ditekan, layar langsung menuju hasilnya.

## Pembaruan terakhir

**Versi 2.5.0, 2 Januari 2027**

- Lebih tahan terhadap percobaan pembobolan. Alamat asing dihentikan sebelum sampai ke aplikasi, dan kiriman yang rusak diabaikan.
- Satu orang tidak bisa lagi menghabiskan tenaga server dengan meminta banyak perhitungan sekaligus.
- 43 tes baru yang meniru percobaan itu.
- Rinciannya ada di [10 · Keamanan](docs/10-keamanan.md).

**Versi 2.4.1, 2 Januari 2027**

- Bidak langsung turun saat jari diangkat, juga setelah jari ditahan atau di HP yang lambat.

**Versi 2.4.0, 1 Januari 2027**

- HP mendapat gerakan yang setara dengan laptop.
- Isian lebih rapat, semua kolom tabel tarif muat, dan tombol titik tiga tidak lagi menutupi isi.
- Lima tes baru untuk sentuhan jari.

Versi sebelumnya ada di [status proyek](docs/konteks/status.md).

## Hasil singkat

- Diperkirakan masih kurang sekitar 49.500 colokan umum di 33.643 kode pos.
- Lima puluh lokasi pilihan aplikasi menjangkau **28,0%** dari kekurangan itu. Memilih kode pos dengan kekurangan terbesar satu per satu hanya menjangkau 18,1%, dan memilih kode pos paling ramai stasiun hanya 6,6%.
- Hasil 50 lokasi itu terbukti yang terbaik untuk data dan jangkauan 10 km tersebut.
- Model kebutuhan menjelaskan 73,8% perbedaan antarwilayah pada wilayah yang tidak pernah dilihatnya.

## Menjalankan di komputer sendiri

Butuh Python 3.11 atau lebih baru.

```bash
git clone https://github.com/ketsar28/spklu-location-optimizer.git
cd spklu-location-optimizer
python -m venv .venv
.venv\Scripts\activate            # Windows. Di macOS dan Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run spklu_app.py        # http://localhost:8501
```

Dengan Docker, aplikasi web dan REST API menyala bersama:

```bash
docker compose up --build         # web di :8501, API di :8000/docs
```

Tidak perlu akun, database, atau kunci apa pun.

## Dokumentasi

| Dokumen | Isi |
|---|---|
| [01 · Fitur](docs/01-fitur.md) | Cara memakai setiap halaman |
| [02 · Arsitektur](docs/02-arsitektur.md) | Susunan folder dan alur data |
| [03 · Model kebutuhan](docs/03-model-kebutuhan.md) | Data, model, dan ketepatannya |
| [04 · Pemilihan lokasi](docs/04-pemilihan-lokasi.md) | Cara menghitung kekurangan dan memilih lokasi |
| [05 · Kelayakan](docs/05-kelayakan.md) | Rumus biaya dan asal angka bawaannya |
| [06 · REST API](docs/06-api.md) | Alamat, contoh permintaan, dan jawabannya |
| [07 · Pengujian](docs/07-pengujian.md) | Jenis tes, cara menjalankan, dan hasil ukur kecepatan |
| [08 · Panduan operasional](docs/08-panduan-operasional.md) | Rilis, memperbarui data, dan mengatasi gangguan |
| [09 · Teknologi](docs/09-teknologi.md) | Paket, layanan, dan alasan memakainya |
| [10 · Keamanan](docs/10-keamanan.md) | Perlindungan yang terpasang dan kebiasaan yang perlu dijaga |
| [Konteks proyek](docs/konteks/README.md) | Bahan untuk siapa pun yang akan melanjutkan proyek ini, termasuk rencana fitur |

## Data

Stasiun dan mobil listrik dari [Alternative Fuels Data Center](https://afdc.energy.gov), per 18 September 2025. Penduduk, pekerja, dan usaha dari [Census Bureau](https://www.census.gov).

## Pembuat

Muhammad Ketsar Ali Abi Wahid · [LinkedIn](https://www.linkedin.com/in/ketsarali/) · [Instagram](https://www.instagram.com/ketsar.aaw/) · [GitHub](https://github.com/ketsar28)
