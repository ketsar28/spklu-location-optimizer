import streamlit as st

from spklu.data import about, stations
from spklu.demand import model
from ui.tata_letak import REPO, angka, card, chart, numbers, page_header, persen

page_header(
    "Cara kerja",
    "Dari mana angkanya, seberapa bisa dipercaya, dan apa yang belum diperhitungkan.",
    ("tppbppopt", "pbpppopmp", "tpppkpppb"),
)
report = model().report
facts = about()
after = report["sesudah"]
ports = stations().query("public")[["level2", "fast"]].to_numpy().sum()
day, month, year = facts["diambil"][8:].lstrip("0"), facts["diambil"][5:7], facts["diambil"][:4]
MONTHS = "Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember"
date = f"{day} {MONTHS.split()[int(month) - 1]} {year}"

with card("angka"):
    numbers(
        [
            {"label": "Kode pos dihitung", "value": facts["wilayah"], "tone": "utama"},
            {"label": "Stasiun umum", "value": facts["stasiun_umum"], "note": f"per {date}"},
            {"label": "Colokan umum", "value": int(ports)},
        ],
        key="angka_cara",
    )

with st.container(key="tata"):
    left, right = st.columns(2)
with left, card("langkah"):
    st.subheader("1. Memperkirakan kebutuhan")
    st.write(
        "Model mempelajari hubungan antara ciri wilayah dan jumlah colokan umum di seluruh "
        "Amerika Serikat. Cirinya: pekerja, usaha, penduduk, luas, pendidikan, apartemen, mobil "
        "listrik, dan keramaian di sekitarnya. Jumlah stasiun yang sudah ada tidak dipakai "
        "sebagai ciri, karena itu justru yang ingin dinilai."
    )
    st.subheader("2. Menghitung kekurangan")
    st.write(
        "Orang juga mengisi daya di kode pos sebelah. Jadi kebutuhan dan colokan dijumlahkan "
        "dalam radius yang Anda pilih. Bila wajarnya ada 100 colokan dan baru ada 60, wilayah "
        "di dalamnya dianggap kurang 40%."
    )
    st.subheader("3. Memilih lokasi")
    st.write(
        "Setiap titik tengah kode pos menjadi calon lokasi. Aplikasi mencari kombinasi yang "
        "menjangkau kekurangan paling banyak, tanpa menghitung wilayah yang sama dua kali. "
        "Hasilnya disertai bukti seberapa dekat dengan jawaban terbaik yang mungkin."
    )
with right, card("tepat"):
    st.subheader("Seberapa tepat perkiraannya")
    st.write(
        "Diuji pada wilayah yang tidak pernah dilihat model. Angkanya adalah bagian perbedaan "
        "antarwilayah yang bisa dijelaskan."
    )
    chart(
        {
            "type": "mendatar",
            "rows": [
                {"label": label, "value": value, "text": persen(value, 1)}
                for label, value in (
                    ("Model ini", report["model"]["dijelaskan"]),
                    ("Hanya jumlah penduduk", report["sebanding_penduduk"]["dijelaskan"]),
                )
            ],
        },
        key="grafik_tepat",
    )
    st.write(
        f"Rata-rata meleset {angka(report['model']['galat_rata'], 1)} colokan per kode pos. "
        "Perkiraannya lebih berguna untuk membandingkan wilayah daripada sebagai angka pasti."
    )

with right, card("sesudah"):
    st.subheader("Diuji dengan stasiun yang dibuka kemudian")
    st.write(
        f"Setelah {date} dibuka {angka(after['stasiun_baru'])} stasiun baru di "
        f"{after['negara_bagian']} negara bagian. Inilah bagian colokan barunya yang berada di "
        "5% wilayah teratas menurut setiap cara."
    )
    chart(
        {
            "type": "mendatar",
            "rows": [
                {"label": label, "value": after[name], "text": persen(after[name], 1)}
                for label, name in (
                    ("Kebutuhan menurut model", "model"),
                    ("Stasiun yang sudah ada", "stasiun_yang_ada"),
                    ("Jumlah penduduk", "penduduk"),
                )
            ],
        },
        key="grafik_sesudah",
    )
    st.write(
        "Model setara dengan melihat stasiun yang sudah ada, padahal tidak memakainya. "
        "Data California tidak ikut dalam uji ini karena belum lengkap."
    )

with left, card("ingat"):
    st.subheader("Yang perlu diingat")
    st.markdown(
        """
- "Wajar" berarti sesuai kebiasaan Amerika Serikat saat ini, bukan jumlah ideal.
- Kekurangan di peta tidak berarti pasar akan membangun di sana. Stasiun baru cenderung muncul di
  tempat yang sudah ramai, dan itulah sebabnya kekurangannya bertahan.
- Jarak dihitung lurus, belum mengikuti jalan.
- Lokasi berupa titik tengah kode pos. Ketersediaan lahan, izin, dan sambungan listriknya tetap
  harus diperiksa di tempat.
- Lalu lintas jalan tol belum dihitung, sehingga kebutuhan perjalanan jauh belum tergambar.
"""
    )

with right, card("sumber"):
    st.subheader("Sumber data")
    st.markdown(
        f"""
- Stasiun dan mobil listrik terdaftar: [Alternative Fuels Data Center](https://afdc.energy.gov),
  Departemen Energi Amerika Serikat, per {date}.
- Penduduk, pendidikan, dan hunian:
  [American Community Survey 2024](https://www.census.gov/programs-surveys/acs).
- Pekerja dan usaha:
  [ZIP Codes Business Patterns 2022](https://www.census.gov/programs-surveys/cbp.html).
- Peta dasar: © [OpenStreetMap](https://www.openstreetmap.org/copyright) dan
  [CARTO](https://carto.com/attributions).
- Angka bawaan halaman Biaya dan asalnya:
  [catatan kelayakan]({REPO}/blob/main/docs/05-kelayakan.md).

Penjelasan lengkap dan cara menjalankannya sendiri ada di [GitHub]({REPO}).
"""
    )
