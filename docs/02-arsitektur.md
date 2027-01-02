# 02 · Arsitektur

```text
spklu_app.py          pintu masuk aplikasi web
app_pages/            satu berkas per halaman
ui/                   gaya, tata letak, dan komponen peramban
  komponen/           HTML, CSS, dan JavaScript setiap komponen
spklu/                semua perhitungan, tanpa Streamlit maupun FastAPI
api/                  REST API
data/                 data siap pakai dan bobot model
static/               huruf, logo, pustaka peta, dan titik untuk peta
scripts/              mengambil data, melatih model, menyiapkan peta dan situs
situs/                halaman pengenalan untuk mesin pencari
tests/                unit, api, ui, browser, dan performa
riset/                penelitian awal, tidak dipakai aplikasi
```

## Alur

```mermaid
flowchart LR
  A[AFDC dan Census Bureau] -->|ambil_data.py| B[data/*.parquet]
  B -->|latih_model.py| C[data/model.json]
  B --> D[spklu/]
  C --> D
  D --> E[Aplikasi web]
  D --> F[REST API]
  D -->|buat_data_peta.py| G[static/*.bin dan *.json]
  G --> E
  G -->|buat_situs.py| H[Halaman pengenalan]
```

## Isi `spklu/`

| Berkas | Tugas |
|---|---|
| `data.py` | Membaca data, sekali per proses |
| `geo.py` | Jarak, titik terdekat, dan matriks jangkauan |
| `demand.py` | Model kebutuhan, alasan, dan simulasi |
| `coverage.py` | Pencarian kombinasi lokasi terbaik |
| `planning.py` | Menyatukan kebutuhan, stasiun, dan pencarian menjadi rencana |
| `costs.py` | Arus kas dan titik impas |
| `network.py` | Saringan, pertumbuhan, dan zona stasiun |
| `candidates.py` | Membaca daftar calon lokasi |
| `export.py` | CSV dan GeoJSON |
| `bigquery.py` | Ringkasan opsional dari BigQuery |

## Keputusan penting

- **Data ikut di repo.** Halaman terbuka tanpa menunggu layanan lain. Versi lama menunggu BigQuery pada setiap kunjungan.
- **Model berupa JSON.** Hanya sembilan bobot, jadi tidak perlu pickle maupun scikit-learn saat aplikasi berjalan.
- **Peta digambar di peramban.** Koordinat 76 ribu stasiun dikirim sekali sebagai berkas biner 613 KB, lalu digambar dengan WebGL.
- **Jawaban tantangan dihitung lebih dulu.** `scripts/buat_papan.py` mencari lima lokasi terbaik di setiap kota dan menolak hasil yang belum terbukti terbaik. Peramban hanya menghitung nilai pengunjung.
- **Satu perhitungan besar dalam satu waktu.** Antrean di `ui/antrean.py` menjaga memori server kecil dan membagi giliran dengan adil antaralamat. Hasilnya disimpan untuk 48 pengaturan terakhir.
