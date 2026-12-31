from dataclasses import replace

import streamlit as st

from spklu.costs import Assumptions, evaluate
from spklu.errors import SpkluError
from ui.tata_letak import angka, card, chart, dolar, numbers, page_header, persen, table, verdict

page_header(
    "Biaya",
    "Isi biaya dan tarifnya untuk melihat kapan modal satu lokasi kembali, "
    "dan seberapa ramai harus dipakai.",
    ("tkpppppkt", "pkkppkkpp", "tkkkpkkkp"),
)
base = Assumptions()


def years(value: float | None, limit: int) -> str:
    return f"{angka(value, 1)} tahun" if value is not None else f"lebih dari {limit} tahun"


with card("isian"):
    one, two, three = st.columns(3, gap="large")
    ports = one.slider("Jumlah colokan", 1, 40, base.ports)
    use = two.slider(
        "Waktu terpakai (%)",
        1,
        60,
        round(base.utilization * 100),
        help="Bagian dari sehari saat colokan sedang mengisi mobil. 16% berarti hampir 4 jam.",
    )
    span = three.slider("Jangka waktu (tahun)", 3, 20, base.years)
    price = one.number_input("Tarif jual (dolar per kWh)", 0.0, 3.0, base.price_kwh, 0.01)
    cost = two.number_input(
        "Biaya bangun per colokan (dolar)", 0, 1_000_000, int(base.cost_per_port), 5_000
    )
    grant = three.slider("Ditanggung hibah (%)", 0, 100, 0)
    with st.expander("Asumsi lainnya"):
        one, two, three = st.columns(3, gap="large")
        power = one.number_input("Daya per colokan (kW)", 7, 500, int(base.port_kw), 10)
        average = two.number_input(
            "Daya rata-rata saat mengisi (kW)", 3, 500, min(int(base.average_kw), power), 5
        )
        energy = three.number_input(
            "Harga beli listrik (dolar per kWh)", 0.0, 2.0, base.energy_cost_kwh, 0.005, "%.3f"
        )
        peak = one.number_input(
            "Biaya beban puncak (dolar per kW per bulan)",
            0.0,
            100.0,
            float(base.demand_charge_kw),
            1.0,
        )
        upkeep = two.number_input(
            "Perawatan per colokan (dolar per tahun)", 0, 100_000, int(base.upkeep_per_port), 500
        )
        growth = one.slider("Kenaikan pemakaian per tahun (%)", 0, 50, round(base.growth * 100))
        discount = three.slider("Tingkat diskonto (%)", 0, 25, round(base.discount_rate * 100))

try:
    rules = replace(
        base,
        ports=ports,
        utilization=use / 100,
        price_kwh=price,
        cost_per_port=cost,
        grant_share=grant / 100,
        years=span,
        port_kw=power,
        average_kw=average,
        energy_cost_kwh=energy,
        demand_charge_kw=peak,
        upkeep_per_port=upkeep,
        growth=growth / 100,
        discount_rate=discount / 100,
    )
    result = evaluate(rules)
except SpkluError as error:
    st.error(str(error))
    st.stop()

with st.container(key="tata"):
    left, right = st.columns([5, 7])

with left:
    even = result.break_even_utilization
    if result.payback_years is None:
        title = f"Modal belum kembali dalam {span} tahun"
    elif result.payback_years == 0:
        title = "Tidak ada modal yang perlu dikembalikan"
    else:
        title = f"Modal kembali dalam {years(result.payback_years, span)}"
    detail = (
        "Dengan tarif ini, setiap kWh dijual lebih murah dari biaya listriknya."
        if even is None and price * (1 - base.fee_share) <= energy / base.efficiency
        else "Modalnya tidak bisa kembali dalam jangka waktu ini, seramai apa pun."
        if even is None
        else f"Supaya impas dalam {span} tahun, colokan harus terpakai {persen(even, 1)} dari "
        f"waktu, atau {angka(even * 24, 1)} jam sehari."
    )
    with st.container(key="putusan"):
        verdict(title, detail, short=result.payback_years is None)

    with card("angka"):
        numbers(
            [
                {
                    "label": "Modal awal",
                    "text": dolar(result.investment),
                    "note": f"{ports} colokan" + (f", {grant}% ditanggung hibah" if grant else ""),
                    "tone": "utama",
                },
                {
                    "label": "Laba operasi tahun pertama",
                    "text": dolar(result.yearly[0]),
                    "note": f"dari pendapatan {dolar(result.revenue)}",
                    "tone": "kurang" if result.yearly[0] < 0 else "",
                },
                {
                    "label": "Nilai kini bersih",
                    "text": dolar(result.present_value),
                    "note": f"diskonto {discount}% per tahun",
                    "tone": "kurang" if result.present_value < 0 else "",
                },
                {
                    "label": "Listrik terjual per tahun",
                    "value": round(result.energy_kwh / 1000),
                    "after": " MWh",
                },
            ],
            key="angka_biaya",
        )

with right, card("saldo"):
    st.subheader("Saldo dari tahun ke tahun")
    first, last = dolar(result.cumulative[0]), dolar(result.cumulative[-1])
    chart(
        {
            "type": "batang",
            "format": "dolar",
            "unit": "Akhir tahun",
            "name": "Saldo",
            "labels": [str(i) for i in range(len(result.cumulative))],
            "values": [round(v) for v in result.cumulative],
            "alt": f"Saldo dari {first} sampai {last}",
        },
        key="saldo_biaya",
    )

with card("beda"):
    st.subheader("Kalau tarif atau keramaiannya berbeda")
    st.write("Lama modal kembali untuk tiga tarif dan beberapa tingkat keramaian.")
    uses = sorted({0.08, 0.16, 0.24, 0.32, rules.utilization})
    prices = [round(price * part, 2) for part in (0.8, 1, 1.2)]
    rows = []
    for value in uses:
        cells = [evaluate(replace(rules, utilization=value, price_kwh=p)) for p in prices]
        name = f"{persen(value)} dari waktu" + (
            " (isian Anda)" if value == rules.utilization else ""
        )
        rows.append([name, *(years(c.payback_years, span) for c in cells)])
    table(
        [("Terpakai", ""), *((f"${angka(p, 2)} per kWh", "angka") for p in prices)],
        rows,
        "Lama modal kembali",
    )
    st.caption(
        "Perkiraan kasar untuk membandingkan pilihan, bukan nasihat investasi. Biaya sambungan "
        "listrik setiap tempat bisa sangat berbeda. Asal angka bawaannya ada di halaman Cara kerja."
    )
