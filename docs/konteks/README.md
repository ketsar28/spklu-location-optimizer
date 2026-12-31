# Konteks proyek SPKLU Optimizer

Mulai dari sini bila baru pertama kali membuka proyek ini, atau akan melanjutkannya.

**Kalimat pembuka untuk percakapan baru:**

> Baca `docs/konteks/README.md`, `aturan.md`, dan `status.md`, lalu berkas lain yang disarankan tabel di README itu untuk pekerjaan ini. Ikuti aturannya. Setelah itu kerjakan: ...

Kalimat siap salin lainnya ada di [contoh-permintaan.md](contoh-permintaan.md).

## Proyek ini dalam satu paragraf

Aplikasi web yang memilih lokasi stasiun pengisian mobil listrik di Amerika Serikat. Model regresi Poisson memperkirakan jumlah colokan yang wajar di setiap kode pos, selisihnya dengan yang ada menjadi kekurangan, lalu pencarian kombinasi memilih lokasi yang menjangkau paling banyak. Tampilannya memakai Streamlit, tersedia juga REST API dengan FastAPI. Tidak ada database maupun login. Alamatnya https://spklu.ketsarali.my.id, dirilis dengan menandai versi. Salinan cadangan di Streamlit Cloud mengikuti `main`.

## Isi folder ini

| Berkas | Isi |
|---|---|
| [aturan.md](aturan.md) | Hal yang harus dijaga |
| [status.md](status.md) | Keadaan sekarang dan yang menunggu pemilik |
| [kode.md](kode.md) | Letak kode, bentuk data, dan jebakan |
| [pengetahuan.md](pengetahuan.md) | Istilah, kolom data, dan angka |
| [keahlian.md](keahlian.md) | Keahlian per jenis pekerjaan dan rujukan resminya |
| [resep.md](resep.md) | Langkah untuk pekerjaan yang berulang |
| [tampilan.md](tampilan.md) | Warna, susunan, dan gaya bahasa |
| [rencana/](rencana/README.md) | Yang masih kurang, satu berkas per fitur |
| [contoh-permintaan.md](contoh-permintaan.md) | Kalimat siap salin untuk memulai pekerjaan |

## Yang dibaca menurut pekerjaan

`aturan.md` dan `status.md` selalu dibaca. Tambahannya:

| Pekerjaan | Baca juga |
|---|---|
| Fitur baru | Berkasnya di `rencana/`, `kode.md`, `resep.md` |
| Pemilihan lokasi | [04 · Pemilihan lokasi](../04-pemilihan-lokasi.md) |
| Model atau data | `pengetahuan.md`, [03 · Model kebutuhan](../03-model-kebutuhan.md) |
| Biaya | [05 · Kelayakan](../05-kelayakan.md) |
| Tampilan | `tampilan.md`, `kode.md` |
| API | [06 · REST API](../06-api.md), `resep.md` |
| Bug | `kode.md`, bagian jebakan |
| Rilis atau gangguan | [08 · Panduan operasional](../08-panduan-operasional.md) |

## Menjaga folder ini tetap benar

- Perbarui `status.md` setiap selesai satu pekerjaan.
- Keputusan baru dari pemilik ditulis di `aturan.md`, jebakan baru di `kode.md`.
- Bila isi folder ini berbeda dengan kode, kode yang benar. Perbaiki dokumennya.
- Jangan menulis kata sandi, token, atau data pribadi. Folder ini terbuka untuk umum.
