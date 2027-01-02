import math

import streamlit as st

from spklu import bigquery, network
from spklu.data import STATE_NAMES, about
from spklu.errors import SpkluError
from ui import data
from ui.peta import network_map, network_names
from ui.tata_letak import angka, card, chart, numbers, page_header, persen, polos, table

page_header(
    "Stasiun yang ada",
    "Lihat siapa sudah membangun di mana, dan seberapa cepat bertambah sejak 2010.",
    ("tbpbbppbt", "bbpbbbpbb", "tpbbpbbbp"),
)
KIND_NAMES = {"semua": "Semua", "cepat": "Pengisian cepat", "biasa": "Pengisian biasa"}

with card("saring"):
    one, two, three, four = st.columns([5, 4, 5, 4], gap="medium")
    states = one.multiselect(
        "Wilayah",
        list(STATE_NAMES),
        format_func=STATE_NAMES.get,
        placeholder="Seluruh Amerika Serikat",
    )
    networks = two.multiselect("Jaringan", network_names(), placeholder="Semua jaringan")
    kind = three.segmented_control(
        "Jenis", list(KIND_NAMES), format_func=KIND_NAMES.get, default="semua", required=True
    )
    zones = four.slider(
        "Bagi menjadi zona",
        1,
        network.MAX_ZONES,
        1,
        help="Mengelompokkan stasiun yang berdekatan, misalnya untuk membagi wilayah kerja tim. "
        "1 berarti tidak dibagi.",
    )
zones = zones if zones > 1 else 0
states, networks = sorted(set(states)), sorted(set(networks))

FACILITIES = {
    "HOTEL": "Hotel",
    "INN": "Penginapan",
    "CAR_DEALER": "Dealer mobil",
    "PUBLIC": "Tempat umum",
    "PARKING_LOT": "Lahan parkir",
    "PARKING_GARAGE": "Gedung parkir",
    "PAY_GARAGE": "Gedung parkir berbayar",
    "STREET_PARKING": "Parkir tepi jalan",
    "OTHER": "Tidak digolongkan",
    "SHOPPING_CENTER": "Pusat belanja",
    "SHOPPING_MALL": "Mal",
    "GROCERY": "Toko bahan makanan",
    "CONVENIENCE_STORE": "Minimarket",
    "RESTAURANT": "Restoran",
    "MUNI_GOV": "Kantor pemerintah kota",
    "OFFICE_BLDG": "Gedung kantor",
    "GAS_STATION": "SPBU",
    "TRAVEL_CENTER": "Tempat istirahat perjalanan",
    "COLLEGE_CAMPUS": "Kampus",
    "MULTI_UNIT_DWELLING": "Apartemen",
    "PARK": "Taman",
    "HOSPITAL": "Rumah sakit",
    "LIBRARY": "Perpustakaan",
    "UTILITY": "Perusahaan listrik",
    "AIRPORT": "Bandara",
    "SCHOOL": "Sekolah",
    "REC_SPORTS_FACILITY": "Sarana olahraga",
    "BREWERY_DISTILLERY_WINERY": "Pabrik bir dan anggur",
}


def shares(counts) -> list[dict]:
    return [
        {
            "label": FACILITIES.get(label, label),
            "value": int(value),
            "text": persen(value / counts.sum(), 1),
        }
        for label, value in counts.items()
    ]


try:
    view = data.network_view(tuple(states), tuple(networks), kind, zones)
except SpkluError as error:
    st.error(polos(error))
    st.stop()
if not view["count"]:
    st.info("Tidak ada stasiun dengan saringan ini. Coba kurangi saringannya.")
    st.stop()

growth = view["growth"]
with st.container(key="tata"):
    wide, side = st.columns([8, 4])
with wide:
    network_map(
        tuple(states),
        tuple(networks),
        kind,
        growth,
        view["zones"],
        math.cos(math.radians(view["middle"])),
        key="peta_stasiun",
    )
date = about()["diambil"]
last_full = growth[growth["year"] == int(date[:4]) - 1]
before = growth[growth["year"] == int(date[:4]) - 2]
rise = None
if len(last_full) and len(before) and before["total"].iat[0]:
    rise = last_full["added"].iat[0] / before["total"].iat[0]
with side, card("angka"):
    numbers(
        [
            {"label": "Stasiun umum", "value": view["count"], "tone": "utama"},
            {"label": "Colokan", "value": view["ports"]},
            {
                "label": "Colokan cepat",
                "value": view["fast"],
                "note": f"{persen(view['fast'] / max(view['ports'], 1))} dari semua colokan",
            },
            {
                "label": f"Pertumbuhan {int(date[:4]) - 1}",
                "text": f"+{persen(rise)}" if rise is not None else "-",
                "note": "stasiun yang masih beroperasi",
            },
        ],
        key="angka_stasiun",
    )

with side, card("jaringan"):
    st.subheader("Jaringan")
    chart({"type": "mendatar", "rows": shares(view["networks"])}, key="grafik_jaringan")

with st.container(key="tata_dua"):
    one, two = st.columns([7, 5])
with one, card("tumbuh"):
    st.subheader("Stasiun baru per tahun")
    year = int(date[:4])
    chart(
        {
            "type": "batang",
            "format": "bulat",
            "name": "Stasiun baru",
            "unit": "Tahun",
            "labels": growth["year"].astype(str).tolist(),
            "values": growth["added"].astype(int).tolist(),
            "notes": [f"Total: {angka(total)}" for total in growth["total"]],
            "alt": "Jumlah stasiun baru setiap tahun sejak 2010",
        },
        key="grafik_tumbuh",
    )
    st.caption(
        "Batang 2010 mencakup tahun-tahun sebelumnya dan yang tanggalnya tidak tercatat. "
        f"Data {year} baru sampai September. "
        "Stasiun yang sudah tutup tidak tercatat."
    )

with two, card("tempat"):
    st.subheader("Tempat berdirinya")
    if len(view["facilities"]):
        chart({"type": "mendatar", "rows": shares(view["facilities"])}, key="grafik_tempat")
    st.caption(f"Tempatnya hanya tercatat untuk {persen(view['recorded'])} stasiun.")

if view["zones"] is not None:
    with card("zona"):
        st.subheader("Zona")
        table(
            [
                ("Zona", "angka"),
                ("Terutama di", ""),
                ("Stasiun", "angka"),
                ("Colokan", "angka"),
                ("Setahun terakhir", "angka"),
                ("Jaringan terbanyak", "tambahan"),
            ],
            [
                [
                    r.zone + 1,
                    r.states,
                    angka(r.stations),
                    (angka(r.ports), f"{angka(r.fast)} cepat"),
                    f"+{angka(r.recent)}",
                    r.network,
                ]
                for r in view["zones"].itertuples()
            ],
            "Zona",
        )
elif zones:
    st.info("Stasiun yang tersaring terlalu sedikit untuk dibagi menjadi zona.")


def account() -> dict | None:
    """Kunci BigQuery dari pengaturan rahasia, bila ada."""
    try:
        return st.secrets.get("gcp_service_account")
    except FileNotFoundError:
        return None


if secret := account():
    with st.expander("Data langsung dari BigQuery"):
        st.write("Jumlah stasiun aktif per negara bagian, dihitung saat tombolnya ditekan.")
        if st.button("Ambil sekarang"):
            try:
                with st.spinner("Menunggu BigQuery"):
                    found = bigquery.summary(
                        secret, st.secrets.get("bigquery_table", bigquery.TABLE)
                    )
                table(
                    [("Negara bagian", ""), ("Bahan bakar", ""), ("Stasiun", "angka")],
                    [
                        [r.state, r.fuel_type, angka(r.stations)]
                        for r in found.sort_values("stations", ascending=False).itertuples()
                    ],
                    "Ringkasan BigQuery",
                )
            except SpkluError as error:
                st.error(polos(error))
