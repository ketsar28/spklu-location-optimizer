"""Jarak di permukaan bumi dan pencarian tetangga."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

EARTH_KM = 6371.0088


def distance_km(lat1, lon1, lat2, lon2):
    """Jarak garis lurus mengikuti lengkung bumi (haversine), dalam kilometer."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2)
    )
    half = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(half, 0, 1)))


def _on_sphere(points) -> np.ndarray:
    lat, lon = np.radians(np.asarray(points, dtype=float).reshape(-1, 2)).T
    return EARTH_KM * np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


def _chord(radius_km: float) -> float:
    return 2 * EARTH_KM * np.sin(radius_km / (2 * EARTH_KM))


def within(points, others, radius_km: float) -> csr_matrix:
    """Matriks 0/1: baris i kolom j bernilai 1 bila `others[j]` berada dalam radius `points[i]`."""
    left, right = cKDTree(_on_sphere(points)), cKDTree(_on_sphere(others))
    pairs = left.sparse_distance_matrix(right, _chord(radius_km), output_type="ndarray")
    ones = np.ones(len(pairs), dtype=np.float64)
    return csr_matrix((ones, (pairs["i"], pairs["j"])), shape=(left.n, right.n))


def nearest(points, others, count: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Jarak (km) dan nomor `count` titik terdekat di `others` untuk setiap titik."""
    chord, index = cKDTree(_on_sphere(others)).query(_on_sphere(points), k=count)
    return 2 * EARTH_KM * np.arcsin(np.clip(chord / (2 * EARTH_KM), 0, 1)), index
