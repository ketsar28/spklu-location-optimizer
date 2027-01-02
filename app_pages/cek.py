import pandas as pd
import streamlit as st

from spklu.data import STATE_NAMES
from spklu.demand import features as traits
from spklu.demand import model, what_if
from spklu.errors import SpkluError
from spklu.planning import RADIUS, area_at, find_area, nearby_stations, similar_areas
from ui import data
from ui.masukan import read_point
from ui.peta import area_map
from ui.tata_letak import angka, card, chart, numbers, page_header, persen, polos, table, verdict

page_header(
    "Cek wilayah",
    "Ketik kode pos atau klik peta untuk melihat apakah stasiunnya sudah cukup, dan alasannya.",
    ("tpppmpppt", "ppmomppbp", "tpbpmpppp"),
)
state = st.session_state
START = "60601"


def _pick() -> None:
    spot = read_point(state.get("peta_cek", {}).get("picked"))
    if not spot:
        return
    try:
        state.kode = area_at(*spot)["zip"]
        state.pop("cek_galat", None)
    except SpkluError as error:
        state.cek_galat = str(error)


if "kode" not in state:
    state.kode = state.get("kode_terakhir") or st.query_params.get("kode", START)[:10]

with st.container(key="tata"):
    side, wide = st.columns([5, 7])
with side, card("cari"), st.container(horizontal=True, vertical_alignment="bottom"):
    st.text_input("Kode pos", key="kode", max_chars=10, width=130)
    radius = st.slider("Radius (km)", *RADIUS, 10, key="radius_cek", width="stretch")

try:
    area = find_area(state.kode)
    nearby = data.around(radius)
except SpkluError as error:
    st.error(polos(error))
    st.stop()
if "cek_galat" in state:
    st.warning(polos(state.pop("cek_galat")))
if state.get("kode_terakhir") != area["zip"]:
    for name in [name for name in state if name.startswith("andai_")]:
        del state[name]  # simulasi wilayah sebelumnya tidak terbawa
state.kode_terakhir = area["zip"]
st.query_params["kode"] = area["zip"]

around = nearby.loc[area.name]
need, ports = around["need_near"], around["ports_near"]
share = max(0.0, 1 - ports / need) if need > 0 else 0.0
missing = max(0.0, need - ports)
place = f"{area['city']}, {STATE_NAMES[area['state']]}"

if need < 1:
    title, short = f"{place} hampir tidak membutuhkan stasiun umum", False
    detail = "Penduduk dan tempat kerjanya sangat sedikit dalam radius ini."
elif share >= 0.1:
    title, short = f"{place} masih kurang {angka(max(1, missing))} colokan", True
    detail = (
        f"Wilayah dengan ciri seperti ini biasanya punya {angka(need)} colokan dalam "
        f"{radius} km. Yang ada baru {angka(ports)}."
    )
else:
    title, short = f"{place} sudah cukup terlayani", False
    detail = f"Dalam {radius} km ada {angka(ports)} colokan. Yang wajar sekitar {angka(need)}."
with side, st.container(key="putusan"):
    verdict(title, detail, short)

near = nearby_stations(area["latitude"], area["longitude"], radius)
with wide:
    area_map(area, radius, near, short, _pick, key="peta_cek")

with side, card("angka"):
    numbers(
        [
            {"label": "Colokan yang wajar ada", "value": round(need), "tone": "utama"},
            {"label": "Colokan yang sudah ada", "value": round(ports)},
            {
                "label": "Belum terpenuhi",
                "value": round(share * 100),
                "after": "%",
                "tone": "kurang" if short else "",
            },
            {"label": "Penduduk kode pos ini", "value": int(area["population"])},
        ],
        key="angka_cek",
    )

with st.container(key="tata_dua"):
    left, right = st.columns(2)
with left, card("faktor"):
    st.subheader("Mengapa angkanya begitu")
    st.write(
        "Garis tengah adalah wilayah rata-rata. Batang ke kanan menaikkan kebutuhan, "
        "batang ke kiri menurunkannya."
    )
    inputs = traits(area.to_frame().T, area.to_frame().T, pd.Series([area["electric"]]).to_numpy())
    factors = model().explain(inputs)
    chart(
        {
            "type": "mendatar",
            "dua": True,
            "rows": [
                {"label": label, "value": value, "text": f"{angka(value, 1)}x"}
                for label, value in factors.items()
            ],
        },
        key="faktor_cek",
    )


@st.fragment
def simulate() -> None:
    st.subheader("Bagaimana jika wilayahnya berubah")
    now = float(area["need"])
    people, jobs = int(area["population"]), int(area["jobs"])
    more_people = st.slider("Penduduk", -50, 200, 0, 5, format="%+d%%", key="andai_penduduk")
    more_jobs = st.slider("Pekerja", -50, 200, 0, 5, format="%+d%%", key="andai_pekerja")
    more_cars = st.slider("Mobil listrik", 0, 300, 0, 10, format="%+d%%", key="andai_mobil")
    then = what_if(
        area,
        area[["population_near", "jobs_near"]],
        float(area["electric"]),
        population=min(200_000, people * (1 + more_people / 100)),
        jobs=min(300_000, jobs * (1 + more_jobs / 100)),
        electric_growth=more_cars / 100,
    )["need"]
    numbers(
        [
            {"label": "Kebutuhan kode pos ini sekarang", "value": round(now, 1), "digits": 1},
            {
                "label": "Setelah berubah",
                "value": round(then, 1),
                "digits": 1,
                "note": f"{'+' if then >= now else ''}{persen(then / now - 1)}" if now else "",
                "tone": "utama",
            },
        ],
        key="angka_andai",
    )


with right, card("andai"):
    simulate()

with st.container(key="tata_tiga"):
    left, right = st.columns(2)
with left, card("terdekat"):
    st.subheader("Stasiun terdekat")
    if near.empty:
        st.write(f"Belum ada stasiun umum dalam {radius} km.")
    else:
        table(
            [
                ("Stasiun", ""),
                ("Jarak", "angka"),
                ("Colokan", "angka"),
                ("Cepat", "angka"),
                ("Jaringan", "tambahan"),
            ],
            [
                [
                    (r.name, f"{r.address}, {r.city}"),
                    f"{angka(r.distance_km, 1)} km",
                    r.level2 + r.fast,
                    r.fast or "-",
                    r.network,
                ]
                for r in near.itertuples(index=False)
            ],
            "Stasiun terdekat",
        )

with right, card("serupa"):
    st.subheader("Wilayah dengan ciri paling mirip")
    st.write("Pembanding untuk menilai apakah perkiraannya masuk akal.")
    table(
        [
            ("Wilayah", ""),
            ("Penduduk", "angka"),
            ("Pekerja", "angka tambahan"),
            ("Colokan wajar", "angka"),
            ("Colokan ada", "angka"),
        ],
        [
            [
                (r.zip, f"{r.city}, {r.state}"),
                angka(r.population),
                angka(r.jobs),
                angka(r.need, 1),
                angka(r.ports),
            ]
            for r in pd.concat([area.to_frame().T, similar_areas(area["zip"])]).itertuples(
                index=False
            )
        ],
        "Wilayah serupa",
    )
