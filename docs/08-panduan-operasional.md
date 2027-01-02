# 08 · Panduan operasional

## Alamat

| Alamat | Isi | Diperbarui saat |
|---|---|---|
| https://spklu.ketsarali.my.id | Aplikasi utama di VPS | Versi baru ditandai dan dipasang |
| https://spklu.ketsarali.my.id/info/ | Halaman pengenalan untuk mesin pencari | Bersama aplikasi utama |
| https://spklu-location-optimizer.streamlit.app | Cadangan gratis di Streamlit Cloud | Setiap push ke `main` |

## Merilis versi baru

1. Jalankan semua tes, lalu ubah `version` di `pyproject.toml` dan `api/main.py`, misalnya menjadi `2.2.1`. Commit dan push.
2. Beri tanda versi yang sama:

   ```bash
   git tag v2.2.1
   git push origin v2.2.1
   ```

3. Tunggu pekerjaan **Rilis** di tab **Actions** selesai, sekitar tiga menit. Image dibuat dan diuji di GitHub, jadi server hanya mengunduh.
4. Di server:

   ```bash
   cd ~/spklu-optimizer
   ./rilis.sh 2.2.1
   ```

Bila versi baru tidak sehat, `rilis.sh` menjalankan lagi versi sebelumnya. Untuk kembali ke versi lama kapan saja, jalankan `./rilis.sh` dengan nomor versi itu.

Bila `infra/compose.yaml` atau `infra/rilis.sh` berubah, salin dulu dari laptop: `scp infra/compose.yaml infra/rilis.sh ubuntu@ALAMAT-SERVER:spklu-optimizer/`.

Bila `infra/nginx.conf` berubah, pasang versi aplikasinya lebih dulu, lalu:

```bash
scp infra/nginx.conf infra/nginx.sh ubuntu@ALAMAT-SERVER:spklu-optimizer/
ssh ubuntu@ALAMAT-SERVER "cd spklu-optimizer && bash nginx.sh"
```

Sertifikat HTTPS tetap dipakai. Bila aturannya salah, yang lama otomatis dipasang lagi.

### Memasang di server baru

Server perlu Docker, nginx, dan certbot.

1. Arahkan domain ke alamat IP server dengan catatan DNS jenis `A`.
2. Buat folder `~/spklu-optimizer`, salin `infra/compose.yaml` dan `infra/rilis.sh` ke dalamnya, lalu jalankan `./rilis.sh` dengan nomor versi terbaru.
3. Salin `infra/nginx.conf` ke `/etc/nginx/sites-available/spklu.ketsarali.my.id`. Bila domainnya lain, ganti di berkas itu, di `compose.yaml`, dan di `scripts/buat_situs.py`. Lalu:

   ```bash
   sudo ln -s /etc/nginx/sites-available/spklu.ketsarali.my.id /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   sudo certbot --nginx -d spklu.ketsarali.my.id --redirect
   ```

### Melihat keadaan di server

```bash
cd ~/spklu-optimizer
sudo docker compose ps
sudo docker compose logs --tail 50
sudo docker stats --no-stream
```

### Streamlit Cloud

Berkas utama `spklu_app.py`, Python 3.11 atau lebih baru. Versi Python hanya bisa dipilih saat aplikasi dibuat, di **Advanced settings**. Bila bermasalah, kembalikan dengan `git revert <commit>` lalu push.

Streamlit Cloud mengambil berkas baru tanpa memulai ulang server. `ui/muat_ulang.py` membuang modul lama dari memori saat berkas di `ui/` atau `spklu/` berubah, supaya halaman baru tidak memanggil kode lama.

## Memperbarui data

1. Daftar kunci gratis di https://developer.nlr.gov/signup/.
2. Isi kuncinya, lalu unduh ulang semuanya:

   ```bash
   set NLR_API_KEY=kunci-anda          # Windows. Di macOS dan Linux: export NLR_API_KEY=...
   python scripts/ambil_data.py --ulang
   python scripts/latih_model.py
   python -m scripts.buat_data_peta
   python scripts/buat_situs.py
   ```

3. Jalankan `pytest`, lalu perbarui angka di README dan [03 · Model kebutuhan](03-model-kebutuhan.md).

Berkas CSV yang diunduh sendiri dari situs AFDC juga bisa dipakai: `python scripts/ambil_data.py --stasiun berkas.csv`.

Tanpa kunci, skrip memakai kunci umum `DEMO_KEY` yang jatahnya kecil. Skrip menolak unduhan yang tidak lengkap.

## Docker

```bash
docker compose up --build -d
docker compose logs -f web
docker compose down
```

## BigQuery (opsional)

Aplikasi berjalan penuh tanpa BigQuery. Untuk menampilkan ringkasan dari tabel sendiri, isi rahasia ini di Streamlit Cloud (**Settings > Secrets**) atau di `.streamlit/secrets.toml` pada komputer sendiri:

```toml
bigquery_table = "proyek.dataset.tabel"   # boleh dikosongkan

[gcp_service_account]
# isi berkas kunci akun layanan
```

Berkas rahasia tidak boleh ikut commit dan sudah ada di `.gitignore`.

## Halaman pengenalan dan mesin pencari

Streamlit mengirim halaman kosong ke mesin pencari. Ada dua hal yang mengatasinya:

- nginx mengisi judul, uraian, dan gambar pratinjau di setiap halaman aplikasi. Teksnya ada di `infra/nginx.conf`.
- Halaman pengenalan dua bahasa di `/info/`, dibuat oleh `scripts/buat_situs.py`. Coba di komputer sendiri dengan `python -m http.server -d situs/hasil`.

Supaya cepat ditemukan:

1. Tambahkan https://spklu.ketsarali.my.id di [Google Search Console](https://search.google.com/search-console). Pilih verifikasi lewat DNS.
2. Kirim `sitemap.xml` di menu **Sitemaps**.
3. Isi **About** di halaman utama repo dengan uraian, alamat aplikasi, dan topik seperti `ev-charging`, `optimization`, `streamlit`.

## Gangguan yang mungkin terjadi

| Gejala | Yang dilakukan |
|---|---|
| Tulisan "Bad Gateway" | Aplikasi di server mati. Lihat `sudo docker compose logs --tail 50`, lalu `sudo docker compose up -d` |
| Kode 429 | Satu alamat membuka terlalu banyak sekaligus. Batasnya ada di `infra/nginx.conf` |
| "Terlalu banyak perhitungan dari jaringan Anda" | Jatah 90 detik per 5 menit untuk satu alamat habis. Pulih sendiri. Batasnya ada di `ui/antrean.py` |
| Halaman baru dijawab "Halaman tidak ada" | Alamatnya belum ada di `infra/nginx.conf` |
| Aplikasi cadangan tertidur | Streamlit Cloud menidurkan aplikasi yang lama tidak dibuka. Tekan tombol bangunkan |
| Peta polos tanpa jalan | Layanan peta dasar CARTO tidak terjangkau. Titik dan lokasi tetap tampil |
| `model.json tidak cocok dengan kode` | Jalankan `python scripts/latih_model.py` |
| Rencana besar terasa lama | Wajar untuk 200 lokasi di seluruh negeri. Pencariannya berhenti setelah sekitar 10 detik, lalu halaman menulis jarak terjauh ke jawaban terbaik |
