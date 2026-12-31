from itertools import combinations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from spklu.coverage import pick_sites
from spklu.geo import within


def problem(seed, areas=30, sites=14, density=0.18):
    rng = np.random.default_rng(seed)
    cover = (rng.random((areas, sites)) < density).astype(float)
    return csr_matrix(cover), rng.integers(1, 50, areas).astype(float)


def value(cover, weight, chosen):
    return weight[np.asarray(cover[:, list(chosen)].sum(axis=1)).ravel() > 0].sum()


@pytest.mark.parametrize("seed", range(12))
def test_sama_dengan_mencoba_semua_kemungkinan(seed):
    cover, weight = problem(seed)
    best = max(value(cover, weight, group) for group in combinations(range(14), 4))
    choice = pick_sites(cover, weight, 4)
    assert choice.covered == pytest.approx(best)
    assert value(cover, weight, choice.chosen) == pytest.approx(best)
    assert choice.gap == pytest.approx(0, abs=1e-4)


@pytest.mark.parametrize("seed", range(6))
def test_lokasi_wajib_selalu_ikut_dan_sisanya_terbaik(seed):
    cover, weight = problem(seed)
    choice = pick_sites(cover, weight, 4, required=np.array([2, 9]))
    others = [site for site in range(14) if site not in (2, 9)]
    best = max(value(cover, weight, (2, 9, *pair)) for pair in combinations(others, 2))
    assert {2, 9} <= set(choice.chosen)
    assert len(choice.chosen) <= 4
    assert choice.covered == pytest.approx(best)


def test_urutan_bangun_dari_tambahan_terbesar():
    cover, weight = problem(3)
    choice = pick_sites(cover, weight, 5)
    assert np.all(np.diff(choice.gains) <= 1e-9)
    assert choice.gains.sum() == pytest.approx(choice.covered)


def test_berhenti_saat_semua_sudah_terjangkau():
    choice = pick_sites(csr_matrix(np.eye(3)), np.array([5.0, 0.0, 2.0]), 3)
    assert sorted(choice.chosen) == [0, 2]
    assert choice.gap == 0


def test_tumpang_tindih_tidak_dihitung_dua_kali():
    # Dua lokasi terbesar menjangkau wilayah yang sama, jadi yang ketiga lebih berguna.
    cover = csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=float))
    choice = pick_sites(cover, np.array([10.0, 10.0, 1.0, 4.0]), 2)
    assert sorted(choice.chosen) == [1, 2]
    assert choice.covered == 25


def test_soal_seukuran_negara_bagian_terbukti_terbaik():
    rng = np.random.default_rng(8)
    points = np.column_stack([rng.uniform(33, 35, 600), rng.uniform(-119, -117, 600)])
    choice = pick_sites(within(points, points, 12), rng.gamma(0.6, 50, 600), 25)
    assert choice.bound >= choice.covered
    assert choice.gap < 0.002


def test_waktu_habis_tetap_memberi_jawaban():
    cover, weight = problem(8, areas=400, sites=300, density=0.02)
    choice = pick_sites(cover, weight, 25, time_limit=0.5)
    assert len(choice.chosen) == 25
    assert choice.bound >= choice.covered > 0
