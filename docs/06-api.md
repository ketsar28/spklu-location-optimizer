# 06 · REST API

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --port 8000
```

Dokumentasi yang bisa dicoba langsung ada di http://localhost:8000/docs.

> API belum memakai kunci akses. Jangan dibuka untuk umum sebelum [pengamanannya](konteks/rencana/pengamanan-api.md) dikerjakan.

| Alamat | Kegunaan |
|---|---|
| `GET /health` | Memeriksa apakah API siap |
| `GET /v1/states` | Daftar negara bagian |
| `POST /v1/plan` | Menyusun rencana lokasi |
| `GET /v1/areas/{kode_pos}` | Kebutuhan dan alasan satu wilayah |
| `POST /v1/areas/{kode_pos}/what-if` | Simulasi perubahan wilayah |
| `POST /v1/cost` | Kelayakan satu lokasi |
| `GET /v1/stations/summary` | Ringkasan stasiun, bisa disaring dengan `state` dan `kind` |

## Menyusun rencana

```bash
curl http://localhost:8000/v1/plan -H "Content-Type: application/json" \
  -d '{"sites": 5, "states": ["CA"], "radius_km": 10}'
```

| Isian | Bawaan | Batas |
|---|---|---|
| `sites` | 50 | 1 sampai 200 |
| `radius_km` | 10 | 2 sampai 50 |
| `goal` | `kekurangan` | `kekurangan`, `penduduk`, `cepat` |
| `states` | kosong | Kode dua huruf. Kosong berarti seluruh negeri |
| `growth` | 0 | 0 sampai 5. `0.2` berarti naik 20% |
| `required`, `excluded` | kosong | Kode pos, atau nama calon |
| `candidates` | kosong | Sampai 2.000 calon berisi `name`, `latitude`, `longitude` |

Jawabannya berisi `sites` yang sudah berurutan, `reached`, `total`, `reached_share`, `max_gap` (0 berarti terbukti terbaik), dan `simple_choice` sebagai pembanding.

## Cek wilayah dan simulasi

```bash
curl "http://localhost:8000/v1/areas/60601?radius_km=10"
curl http://localhost:8000/v1/areas/60601/what-if -H "Content-Type: application/json" \
  -d '{"jobs": 120000, "electric_growth": 0.5}'
```

## Kelayakan

Semua isian boleh kosong dan memakai angka di [05 · Kelayakan](05-kelayakan.md).

```bash
curl http://localhost:8000/v1/cost -H "Content-Type: application/json" \
  -d '{"ports": 6, "price_kwh": 0.55, "utilization": 0.22}'
```

## Kesalahan

Masukan yang salah dijawab dengan status 422 dan `detail` berbahasa Indonesia. Kolom yang tidak dikenal ditolak.
