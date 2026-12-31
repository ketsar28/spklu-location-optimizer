# 05 · Kelayakan

## Rumus

```text
modal          = colokan x biaya per colokan x (1 - hibah)
listrik terjual = colokan x daya rata-rata x 8.760 jam x waktu terpakai
pendapatan     = listrik terjual x tarif
biaya          = listrik terjual / efisiensi x harga beli
               + pendapatan x potongan pembayaran
               + colokan x (daya x bagian beban puncak x biaya beban puncak x 12 + perawatan)
```

Pemakaian naik setiap tahun sampai batas 35%. Balik modal dihitung dari saldo tanpa bunga. Nilai kini bersih memakai tingkat diskonto. Titik impas adalah pemakaian tetap yang mengembalikan modal tepat pada akhir jangka waktu.

## Angka bawaan

| Angka | Nilai | Asal |
|---|---|---|
| Tarif jual | $0,49 per kWh | Rata-rata pengisian cepat, laporan Paren kuartal 3 2025, dikutip [EV Connect](https://www.evconnect.com/blog/latest-ev-charging-industry-report-shows-areas-of-growth-in-2025) dan [Electrek](https://electrek.co/2026/04/23/ev-fast-charging-is-stabilizing-in-the-us-heres-what-changed/) |
| Waktu terpakai | 16% | Laporan Paren kuartal 1 2025, 16,2% |
| Harga beli listrik | $0,145 per kWh | Tarif usaha Juli 2026, 14,53 sen, [EIA](https://www.eia.gov/electricity/monthly/epm_table_grapher.php?+t=epmt_5_3) |
| Biaya bangun | $178.000 per colokan | Rata-rata proyek NEVI menurut [sumber kedua](https://sustainableatlas.org/post/cost-breakdown-ev-charging-infrastructure-economics-capex-opex-and-payback-by-us-3591). Belum dicocokkan dengan sumber pertamanya |
| Biaya beban puncak | $15 per kW per bulan | Di dalam rentang umum $10 sampai $25, [Qmerit](https://qmerit.com/blog/how-much-does-a-commercial-ev-charging-station-cost-the-3-top-factors-to-consider/) |
| Daya | 150 kW | Syarat minimum program NEVI |
| Daya rata-rata saat mengisi | 60 kW | Asumsi |
| Bagian beban puncak | 50% | Asumsi |
| Perawatan | $4.000 per colokan per tahun | Asumsi |
| Potongan pembayaran | 3% | Asumsi |
| Efisiensi | 92% | Asumsi |
| Kenaikan pemakaian | 5% per tahun | Asumsi |
| Diskonto | 8% per tahun | Asumsi |

Dengan semua angka bawaan, modal **belum** kembali dalam 10 tahun. Supaya impas, colokan harus terpakai 21,1% dari waktu.

## Batasan

Perhitungan ini untuk membandingkan pilihan, bukan nasihat investasi. Pajak, bunga pinjaman, dan biaya sambungan listrik setempat belum dihitung.
