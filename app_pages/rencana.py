import re

import streamlit as st

from spklu.candidates import EXAMPLE, read_candidates
from spklu.data import STATE_NAMES
from spklu.errors import SpkluError
from spklu.export import to_csv, to_geojson
from spklu.planning import GOALS, MAX_SITES, RADIUS, Settings
from ui import data
from ui.masukan import read_file
from ui.peta import plan_map
from ui.tata_letak import angka, card, chart, numbers, page_header, persen, polos, table, verdict
from ui.unggah import upload_box

page_header(
    "Rencana lokasi",
    "Pilih wilayah dan jumlah lokasinya. Aplikasi menentukan di mana sebaiknya dibangun, "
    "dan mana yang didahulukan.",
    ("tpmoppbpt", "pomobmpop", "tbpmopkpp"),
)

GOAL_KEYS = list(GOALS)
state = st.session_state


def _from_link() -> dict:
    """Pengaturan dari alamat halaman, supaya rencana bisa dibagikan. Isi yang salah diabaikan."""
    query = st.query_params

    def whole(name, default, low, high):
        text = query.get(name, "")
        return min(high, max(low, int(text))) if text.isdecimal() and len(text) < 6 else default

    asked = dict.fromkeys(query.get("wilayah", "CA")[:400].split(","))
    states = [code for code in asked if code in STATE_NAMES]
    return {
        "states": [] if query.get("wilayah") == "semua" else states or ["CA"],
        "sites": whole("lokasi", 30, 1, MAX_SITES),
        "radius": whole("radius", 10, *RADIUS),
        "goal": query.get("tujuan") if query.get("tujuan") in GOALS else GOAL_KEYS[0],
        "growth": whole("naik", 0, 0, 200),
    }


def _zips(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(re.findall(r"[^\s,;]+", text)))


def _load_candidates() -> None:
    loaded = read_file(state.get("calon_unggah", {}).get("loaded"))
    if not loaded:
        return
    name, text = loaded
    try:
        state.calon = {"name": name, "rows": read_candidates(text)}
        state.pop("calon_galat", None)
    except SpkluError as error:
        state.calon_galat = f"{name}: {error}"


def _drop_candidates() -> None:
    state.pop("calon", None)


if "rencana" not in state or st.query_params:
    start = _from_link()
    if state.get("rencana_tautan") != dict(st.query_params):
        state.rencana = start
        for name, value in start.items():
            state[f"atur_{name}"] = value
        state.rencana_tautan = dict(st.query_params)
for name, value in state.rencana.items():  # isian tetap ada setelah pindah halaman
    state.setdefault(f"atur_{name}", value)

with card("atur"):
    with st.form("atur", border=False):
        one, two, three, four = st.columns([5, 4, 4, 4], gap="medium")
        states = one.multiselect(
            "Wilayah",
            list(STATE_NAMES),
            format_func=STATE_NAMES.get,
            placeholder="Seluruh Amerika Serikat",
            key="atur_states",
            help="Kosongkan untuk seluruh Amerika Serikat. Perhitungannya beberapa detik.",
        )
        sites = two.slider("Jumlah lokasi baru", 1, MAX_SITES, key="atur_sites")
        radius = three.slider("Jangkauan satu lokasi (km)", *RADIUS, key="atur_radius")
        growth = four.slider(
            "Kenaikan kebutuhan (%)",
            0,
            200,
            step=5,
            key="atur_growth",
            help="Untuk merencanakan beberapa tahun ke depan, saat mobil listrik bertambah.",
        )
        one, two = st.columns([13, 4], gap="medium", vertical_alignment="bottom")
        goal = one.radio(
            "Yang dikejar", GOAL_KEYS, format_func=GOALS.get, key="atur_goal", horizontal=True
        )
        pressed = two.form_submit_button("Hitung rencana", type="primary", width="stretch")
        with st.expander("Lokasi wajib dan yang dihindari"):
            one, two = st.columns(2, gap="medium")
            required = one.text_input(
                "Harus dibangun", key="wajib", max_chars=1500, placeholder="90012, 94103"
            )
            excluded = two.text_input(
                "Jangan dipilih", key="hindari", max_chars=1500, placeholder="90210"
            )

    with st.expander("Pakai calon lokasi sendiri", expanded="calon" in state):
        if "calon" in state:
            rows = state.calon["rows"]
            st.markdown(
                f"**{polos(state.calon['name'])}** berisi {angka(len(rows))} calon. "
                "Rencana hanya memilih dari daftar ini."
            )
            table(
                [("Nama", ""), ("Lintang", "angka"), ("Bujur", "angka")],
                [
                    [r.name, angka(r.latitude, 3), angka(r.longitude, 3)]
                    for r in rows.itertuples(index=False)
                ],
                "Calon lokasi",
            )
            st.button("Hapus daftar", on_click=_drop_candidates)
        upload_box(
            "Ganti daftar" if "calon" in state else "Unggah daftar calon",
            _load_candidates,
            "calon_unggah",
        )
        if "calon_galat" in state:
            st.error(polos(state.calon_galat))
        st.download_button("Unduh contoh berkas", EXAMPLE, "contoh-calon.csv", "text/csv")

if pressed:
    states = list(dict.fromkeys(states))
    state.rencana = {
        "states": states, "sites": sites, "radius": radius, "goal": goal, "growth": growth,
    }  # fmt: skip
    state.rencana_khusus = (_zips(required), _zips(excluded))
    link = {
        "wilayah": ",".join(states) or "semua",
        "lokasi": str(sites),
        "radius": str(radius),
        "tujuan": goal,
        "naik": str(growth),
    }
    state.rencana_tautan = link
    st.query_params.from_dict(link)

chosen = state.rencana
must, avoid = state.get("rencana_khusus", ((), ()))
custom = ()
if "calon" in state:
    custom = tuple(state.calon["rows"].itertuples(index=False, name=None))

with st.container(key="tata"):
    wide, side = st.columns([8, 4])

with wide:
    try:
        rules = Settings(
            sites=chosen["sites"],
            radius_km=chosen["radius"],
            goal=chosen["goal"],
            states=tuple(sorted(set(chosen["states"]))),
            growth=chosen["growth"] / 100,
            required=must,
            excluded=avoid,
            custom=custom,
        )
        with st.spinner("Menghitung kombinasi lokasi terbaik"):
            plan = data.plan(rules)
    except SpkluError as error:
        st.error(polos(error))
        st.stop()

    count, share = len(plan.sites), plan.reached / plan.total
    unit = "kekurangan colokan" if rules.goal == "kekurangan" else "penduduk yang dituju"
    where = "seluruh Amerika Serikat"
    if rules.states:
        names = [STATE_NAMES[code] for code in rules.states]
        where = names[0] if len(names) == 1 else f"{len(names)} negara bagian"
    if custom:
        where = "sekitar calon Anda"
    if plan.gap < 0.0005:
        proof = "Tidak ada kombinasi lain yang lebih baik."
    else:
        proof = f"Kombinasi terbaik paling jauh hanya {persen(plan.gap, 1)} lebih tinggi."
    plan_map(plan, key="peta_rencana")

with side:
    with st.container(key="putusan"):
        verdict(
            f"{count} lokasi menjangkau {persen(share, 1)} {unit} di {where}",
            proof
            + (
                f" Jumlahnya kurang dari {rules.sites} karena sisanya tidak menambah jangkauan."
                if count < rules.sites
                else ""
            ),
            short=False,
        )

    first = plan.sites["share"].searchsorted(share / 2) + 1
    with card("angka"):
        numbers(
            [
                {
                    "label": "Terjangkau"
                    if rules.goal != "kekurangan"
                    else "Colokan yang dibutuhkan",
                    "value": round(plan.reached),
                    "note": f"dari {angka(plan.total)} {unit}",
                    "tone": "utama",
                },
                {
                    "label": "Lokasi untuk separuh hasilnya",
                    "value": int(first),
                    "note": f"dari {count} lokasi, dibangun lebih dulu",
                },
                {
                    "label": "Lebih banyak dari cara biasa",
                    "before": "+",
                    "value": round((plan.reached / plan.simple - 1) * 100) if plan.simple else 0,
                    "after": "%",
                    "note": "dibanding memilih wilayah tertinggi satu per satu",
                },
            ],
            key="angka_rencana",
            reveal=pressed,
        )

with st.container(key="tata_dua"):
    one, two = st.columns([7, 5])

with one, card("kurva"):
    st.subheader("Tambahan dari setiap lokasi")
    st.write("Garis yang mulai mendatar berarti lokasi berikutnya tidak banyak menambah.")
    steps = [0, *plan.sites["share"].round(4).tolist()]
    chart(
        {
            "type": "garis",
            "format": "persen",
            "unit": "Lokasi ke",
            "labels": [str(i) for i in range(len(steps))],
            "series": [{"name": "Terjangkau", "values": steps, "color": "biru"}],
            "alt": f"Terjangkau dari 0 sampai {persen(share, 1)} dengan {count} lokasi",
        },
        key="kurva_rencana",
    )

with two, card("banding"):
    st.subheader("Dibanding cara lain")
    chart(
        {
            "type": "mendatar",
            "rows": [
                {"label": label, "value": value / plan.total, "text": persen(value / plan.total, 1)}
                for label, value in (
                    ("Rencana ini", plan.reached),
                    ("Wilayah dengan nilai tertinggi", plan.simple),
                    ("Wilayah paling ramai stasiun", plan.busiest),
                )
            ],
        },
        key="banding_rencana",
    )

with card("urutan"):
    st.subheader("Urutan pembangunan")
    table(
        [
            ("Urutan", "angka"),
            ("Lokasi", ""),
            ("Tambahan", "angka"),
            ("Total", "angka"),
            ("Penduduk terjangkau", "angka tambahan"),
            ("Colokan sudah ada", "angka tambahan"),
            ("Pengisian cepat terdekat", "angka tambahan"),
        ],
        [
            [
                r.order,
                (r.zip, f"{r.city}, {r.state}"),
                angka(r.gain),
                persen(r.share, 1),
                angka(r.population),
                angka(r.ports),
                f"{angka(r.fast_km, 1)} km",
            ]
            for r in plan.sites.itertuples()
        ],
        "Urutan pembangunan",
    )
    with st.container(horizontal=True):
        st.download_button("Unduh CSV", to_csv(plan), "rencana-spklu.csv", "text/csv")
        st.download_button(
            "Unduh GeoJSON", to_geojson(plan), "rencana-spklu.geojson", "application/geo+json"
        )
    if not (custom or must or avoid):
        st.caption("Salin alamat halaman ini untuk membagikan rencana dengan pengaturan yang sama.")
