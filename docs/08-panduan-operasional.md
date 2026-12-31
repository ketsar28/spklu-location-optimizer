# 08 · Panduan operasional

## Rilis

Setiap push ke `main` langsung merilis https://spklu-location-optimizer.streamlit.app. Jalankan semua tes lebih dulu.

Pengaturan di Streamlit Cloud: berkas utama `spklu_app.py`, Python 3.11 atau lebih baru. Versi Python hanya bisa dipilih saat aplikasi dibuat, di **Advanced settings**.

Bila rilis bermasalah, kembalikan dengan `git revert <commit>` lalu push.

## Memperbarui data

1. Daftar kunci gratis di https://developer.nlr.gov/signup/.
2. Isi kuncinya, lalu unduh ulang semuanya:

   ```bash
   set NLR_API_KEY=kunci-anda          # Windows. Di macOS dan Linux: export NLR_API_KEY=...
   python scripts/ambil_data.py --ulang
   python scripts/latih_model.py
   python scripts/buat_data_peta.py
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

Streamlit mengirim halaman kosong ke mesin pencari. Karena itu ada halaman pengenalan statis dalam dua bahasa.

1. Di GitHub buka **Settings > Pages**, lalu pilih **Source: GitHub Actions**.
2. Jalankan alur kerja **Situs** dari tab **Actions**. Alamatnya https://ketsar28.github.io/spklu-location-optimizer/.
3. Tambahkan alamat itu di [Google Search Console](https://search.google.com/search-console). Berkas verifikasinya ditaruh di `situs/publik/`.
4. Kirim `sitemap.xml`.
5. Isi **About** di halaman utama repo dengan uraian, alamat aplikasi, dan topik seperti `ev-charging`, `optimization`, `streamlit`.

## Gangguan yang mungkin terjadi

| Gejala | Yang dilakukan |
|---|---|
| Aplikasi tertidur | Streamlit Cloud menidurkan aplikasi yang lama tidak dibuka. Tekan tombol bangunkan |
| Peta polos tanpa jalan | Layanan peta dasar CARTO tidak terjangkau. Titik dan lokasi tetap tampil |
| `model.json tidak cocok dengan kode` | Jalankan `python scripts/latih_model.py` |
| Rencana besar terasa lama | Wajar untuk 200 lokasi di seluruh negeri. Pencariannya dibatasi sekitar 10 detik |
