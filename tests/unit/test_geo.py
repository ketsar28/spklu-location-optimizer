import numpy as np
import pytest

from spklu.geo import distance_km, nearest, within

LOS_ANGELES, NEW_YORK = (34.0522, -118.2437), (40.7128, -74.0060)


def test_jarak_los_angeles_ke_new_york():
    assert distance_km(*LOS_ANGELES, *NEW_YORK) == pytest.approx(3936, rel=0.002)


def test_radius_sama_dengan_hitungan_jarak():
    rng = np.random.default_rng(1)
    points = np.column_stack([rng.uniform(30, 31, 60), rng.uniform(-98, -97, 60)])
    near = within(points, points, 25).toarray()
    gaps = np.array([[distance_km(*a, *b) for b in points] for a in points])
    assert np.array_equal(near == 1, gaps <= 25)


def test_titik_yang_sama_persis_tetap_terhitung():
    assert within([LOS_ANGELES], [LOS_ANGELES, LOS_ANGELES], 2).sum() == 2


def test_tetangga_terdekat_dalam_kilometer():
    distance, index = nearest([LOS_ANGELES], [NEW_YORK, (34.0, -118.2)])
    assert index[0] == 1
    assert distance[0] == pytest.approx(distance_km(*LOS_ANGELES, 34.0, -118.2))
