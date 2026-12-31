# Pengetahuan

## Istilah

| Istilah | Arti |
|---|---|
| SPKLU | Stasiun pengisian kendaraan listrik umum |
| Colokan | Satu titik pengisian yang bisa dipakai satu mobil. Satu stasiun bisa punya banyak |
| Level 2 | Pengisian biasa, beberapa jam |
| Pengisian cepat | Arus searah, puluhan menit |
| Kode pos | ZIP Code Tabulation Area dari Census Bureau |
| Kebutuhan | Colokan yang wajar ada menurut model |
| Kekurangan | Kebutuhan yang belum terpenuhi dalam radius |
| Celah | Selisih paling jauh dari jawaban terbaik yang mungkin |
| NEVI | Program pemerintah AS untuk membangun pengisian cepat di jalan utama |

## `data/wilayah.parquet`

Satu baris per kode pos, 33.643 baris, terurut menurut `zip`.

| Kolom | Isi |
|---|---|
| `zip`, `city`, `state` | Kode pos, kota, dan negara bagian |
| `latitude`, `longitude` | Titik tengah penduduk |
| `land_km2` | Luas daratan |
| `population`, `income`, `vehicles` | Penduduk, pendapatan tengah, jumlah kendaraan |
| `jobs`, `businesses` | Pekerja dan tempat usaha |
| `apartment_share`, `degree_share` | Bagian apartemen besar dan lulusan sarjana |

`income` dan `vehicles` tidak dipakai model karena tidak menambah ketepatan.

## `data/stasiun.parquet`

Satu baris per stasiun yang beroperasi, 81.330 baris, 76.618 di antaranya untuk umum.

| Kolom | Isi |
|---|---|
| `id`, `name`, `address`, `city`, `state`, `zip` | Identitas dari AFDC |
| `latitude`, `longitude` | Letak |
| `network`, `facility` | Jaringan dan jenis tempat. Jenis tempat hanya tercatat untuk 21% stasiun |
| `public` | Terbuka untuk umum |
| `level2`, `fast` | Jumlah colokan |
| `opened` | Tanggal buka. 310 stasiun tidak punya, dan dihitung sebagai 2010 |

Stasiun yang sudah tutup tidak ada di data, sehingga pertumbuhan tahun lama sedikit terlalu rendah.

## Angka penting

| Angka | Nilai |
|---|---|
| Colokan umum | 227.747 |
| Kekurangan, radius 10 km | 49.471 |
| Terjangkau oleh 50 lokasi | 28,0% |
| Separuh stasiun berada di | 3,9% kode pos |

Angka ini dihitung ulang oleh `scripts/buat_data_peta.py` dan disimpan di `static/beranda.json`.

## Yang mudah disalahartikan

- Kekurangan tidak berarti stasiun di sana pasti laku. Itu harus dilihat bersama halaman Biaya.
- Wilayah tanpa penduduk tetapi banyak pekerja tetap punya kebutuhan, misalnya pusat kota dan bandara.
- Persentase terjangkau selalu dihitung dari wilayah yang dipilih, bukan dari seluruh negeri. Dengan calon sendiri, dihitung dari yang bisa dijangkau calon-calon itu.
