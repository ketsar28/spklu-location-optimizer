# Rencana fitur

Daftar yang masih kurang, diurutkan dari yang paling berguna. Yang sudah selesai dicatat di [status](../status.md). Setiap berkas bisa langsung dijadikan bahan pekerjaan, lihat [contoh permintaan](../contoh-permintaan.md).

Ukuran: **S** satu bagian kode, **M** beberapa bagian, **L** perlu data baru atau perubahan besar.

| Rencana | Manfaat | Ukuran | Syarat |
|---|---|---|---|
| [Data otomatis](data-otomatis.md) | Stasiun selalu terbaru tanpa dikerjakan manual | M | Kunci NLR dari pemilik |
| [Jumlah colokan per lokasi](jumlah-colokan.md) | Rencana langsung bisa dianggarkan | M | - |
| [Jalan utama](jalan-utama.md) | Kebutuhan perjalanan jauh ikut dihitung | L | Data lalu lintas |
| [Data Indonesia](data-indonesia.md) | Bisa dipakai untuk kota di Indonesia | L | Data SPKLU dan penduduk Indonesia |
| [Simpan dan bandingkan rencana](bandingkan-rencana.md) | Dua pilihan dilihat berdampingan | M | - |
| [Dua bahasa](dua-bahasa.md) | Datanya Amerika, sebagian pengguna berbahasa Inggris | M | - |
| [Pengamanan API](pengamanan-api.md) | API bisa dibuka untuk umum | M | Hanya bila API akan dibuka |

Urutan yang disarankan: Data otomatis, Jumlah colokan per lokasi, lalu Dua bahasa.

## Pekerjaan kecil

| Pekerjaan | Catatan |
|---|---|
| Pilih lisensi kode | Tanpa berkas `LICENSE`, orang lain secara hukum tidak boleh memakai ulang kodenya. Pilihannya milik pemilik |
| Cocokkan biaya bangun | $178.000 per colokan berasal dari sumber kedua. Cari angka dari Joint Office of Energy and Transportation |
| Uji kejadian kemudian untuk California | Setelah data terbaru lengkap, jalankan `latih_model.py --sesudah` lagi |
| Kunci versi paket | `requirements.txt` memakai rentang versi |
| Lembar PDF rencana | Peta, urutan, dan biayanya untuk rapat |
| Bereskan Hugging Face | Salinan di sana masih versi lama |

## Susunan berkas rencana

Tujuan, yang dilihat pengguna, cara mengerjakan, batasan, dan syarat selesai. Setelah selesai, hapus berkasnya dan pindahkan ringkasannya ke [status.md](../status.md).
