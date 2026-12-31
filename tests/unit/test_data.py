from spklu.data import STATE_NAMES, about, areas, stations


def test_wilayah_lengkap_dan_tanpa_kembar():
    place = areas()
    assert place["zip"].is_unique and place["zip"].is_monotonic_increasing
    assert place["zip"].str.fullmatch(r"\d{5}").all()
    assert set(place["state"].unique()) == set(STATE_NAMES)
    assert place[["latitude", "longitude", "population", "jobs", "city"]].notna().all().all()


def test_penduduk_sesuai_jumlah_nasional():
    # Sensus ACS 2024 mencatat sekitar 334,9 juta penduduk di 50 negara bagian dan Washington DC.
    assert 325e6 < areas()["population"].sum() < 345e6


def test_wilayah_luar_daratan_tidak_ikut_terhitung():
    # Kode pos Puerto Rico dan Guam pernah tercatat sebagai Florida dan Hawaii.
    assert not areas()["zip"].str.startswith(("006", "007", "009", "969")).any()


def test_stasiun_sesuai_keterangan():
    points = stations()
    assert len(points) == about()["stasiun"] > 80_000
    assert points["id"].is_unique
    assert points["public"].sum() == about()["stasiun_umum"]
    assert set(points["state"].unique()) == set(STATE_NAMES)


def test_mobil_listrik_ada_untuk_setiap_negara_bagian():
    cars = about()["mobil_listrik"]
    assert set(cars) == set(STATE_NAMES)
    assert cars["CA"] == max(cars.values())
    # "Virginia" pernah tertukar dengan "West Virginia" saat halaman sumbernya dibaca.
    assert cars["VA"] > 5 * cars["WV"]
