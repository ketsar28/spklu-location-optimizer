"""Pemilihan lokasi: menjangkau kebutuhan sebanyak mungkin dengan jumlah lokasi terbatas.

Masalah ini dikenal sebagai Maximal Covering Location Problem. Penyelesaiannya:
1. Buang kandidat yang jangkauannya sudah termasuk dalam jangkauan kandidat lain.
2. Susun jawaban awal secara bertahap, lalu perbaiki dengan menukar lokasi.
3. Hitung batas atas dengan relaksasi Lagrange, lalu coret kandidat yang terbukti tidak mungkin
   ikut dalam jawaban yang lebih baik. Biasanya tersisa puluhan dari puluhan ribu.
4. Selesaikan sisanya dengan program bilangan bulat (HiGHS).
"""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, csr_matrix, eye, hstack, vstack

# Di atas ini, membandingkan setiap pasang kandidat memakan memori lebih banyak dari manfaatnya.
MAX_PAIRS = 4e7
# HiGHS baru memeriksa batas waktu di sela langkahnya. Di atas ukuran ini ia berjalan puluhan detik
# tanpa memperbaiki jawaban, jadi hasil pertukaran dan batas Lagrange yang dipakai.
MAX_CELLS = 30_000


@dataclass(frozen=True)
class Choice:
    """Hasil pemilihan. `chosen` urut dari yang paling banyak menambah jangkauan."""

    chosen: np.ndarray
    gains: np.ndarray
    covered: float
    bound: float

    @property
    def gap(self) -> float:
        """Jarak terjauh yang mungkin dari jawaban terbaik. 0 berarti terbukti terbaik."""
        return max(0.0, 1 - self.covered / self.bound) if self.bound > 0 else 0.0


def pick_sites(
    cover: csr_matrix,
    weight: np.ndarray,
    count: int,
    required: np.ndarray | None = None,
    time_limit: float = 20.0,
) -> Choice:
    """Memilih paling banyak `count` kolom `cover` supaya jumlah `weight` yang terjangkau terbesar.

    `cover[j, i]` bernilai 1 bila lokasi i menjangkau wilayah j. `required` berisi lokasi yang
    harus ikut dan sudah termasuk dalam `count`. Bila `time_limit` detik habis, jawaban terbaik
    sejauh itu dikembalikan bersama batas atasnya.
    """
    deadline = monotonic() + time_limit
    weight = np.asarray(weight, dtype=float)
    required = np.asarray([] if required is None else required, dtype=int)
    useful = weight > 0
    cover, weight = cover[useful].tocsc(), weight[useful]
    if len(required):
        done = np.asarray(cover[:, required].sum(axis=1)).ravel() > 0
        base = float(weight[done].sum())
        cover, weight = cover[~done].tocsc(), weight[~done]
    else:
        base = 0.0
    room = count - len(required)

    free = _undominated(cover, weight)
    free = free[~np.isin(free, required)]
    if room <= 0 or not len(free) or not len(weight):
        return _ordered(cover, weight, required, np.array([], dtype=int), base, base)

    small = cover[:, free]
    start = _swap(small, weight, _greedy(small, weight, room), deadline - 0.7 * time_limit)
    picked, bound = _exact(small, weight, room, start, deadline)
    return _ordered(cover, weight, required, free[picked], base, base + bound)


def _undominated(cover: csc_matrix, weight: np.ndarray) -> np.ndarray:
    """Kandidat yang jangkauannya tidak termasuk dalam jangkauan kandidat lain."""
    size = np.diff(cover.indptr)
    if np.square(np.asarray(cover.sum(axis=1)).ravel()).sum() > MAX_PAIRS:
        return np.flatnonzero(size)
    shared = (cover.T @ cover).tocoo()
    inside = (shared.data == size[shared.row]) & (shared.row != shared.col)
    row, col = shared.row[inside], shared.col[inside]
    # Bila dua kandidat sama persis, yang bernomor lebih kecil dipertahankan.
    dropped = row[(size[row] < size[col]) | (row > col)]
    keep = size > 0
    keep[dropped] = False
    return np.flatnonzero(keep)


def _greedy(cover: csc_matrix, weight: np.ndarray, count: int) -> np.ndarray:
    left = weight.copy()
    gain = cover.T @ left
    chosen = []
    rows = cover.tocsr()
    for _ in range(count):
        best = int(np.argmax(gain))
        if gain[best] <= 1e-9:
            break
        chosen.append(best)
        new = cover.indices[cover.indptr[best] : cover.indptr[best + 1]]
        new = new[left[new] > 0]
        gain -= rows[new].T @ left[new]
        left[new] = 0
    return np.array(chosen, dtype=int)


def _value(cover: csc_matrix, weight: np.ndarray, chosen: np.ndarray) -> float:
    return float(weight[np.asarray(cover[:, chosen].sum(axis=1)).ravel() > 0].sum())


def _swap(
    cover: csc_matrix,
    weight: np.ndarray,
    chosen: np.ndarray,
    deadline: float,
    rounds: int = 4,
) -> np.ndarray:
    """Menukar satu lokasi terpilih dengan yang lebih baik sampai tidak ada perbaikan."""
    chosen = chosen.copy()
    times = np.asarray(cover[:, chosen].sum(axis=1)).ravel()
    for _ in range(rounds):
        improved = False
        for slot, old in enumerate(chosen):
            if monotonic() > deadline:
                return chosen
            own = cover.indices[cover.indptr[old] : cover.indptr[old + 1]]
            times[own] -= 1
            best = int(np.argmax(cover.T @ np.where(times > 0, 0, weight)))
            before = weight[own][times[own] <= 0].sum()
            fresh = cover.indices[cover.indptr[best] : cover.indptr[best + 1]]
            after = weight[fresh][times[fresh] <= 0].sum()
            if after > before + 1e-9:
                chosen[slot], own, improved = best, fresh, True
            times[own] += 1
        if not improved:
            break
    return chosen


def _exact(
    cover: csc_matrix, weight: np.ndarray, count: int, start: np.ndarray, deadline: float
) -> tuple[np.ndarray, float]:
    """Program bilangan bulat. Mengembalikan jawaban awal bila waktunya habis lebih dulu."""
    if len(start) < count:  # semua kebutuhan sudah terjangkau
        return start, _value(cover, weight, start)
    ceiling, keep, start = _narrow(cover, weight, start, deadline)
    if cover[:, keep].nnz > MAX_CELLS:
        return start, max(ceiling, _value(cover, weight, start))
    picked, bound = _integer(
        cover[:, keep].tocsc(), weight, count, max(1.0, deadline - monotonic())
    )
    lowest = _value(cover, weight, start)
    if picked is not None and _value(cover, weight, keep[picked]) >= lowest:
        start = keep[picked]
    return start, max(min(bound, ceiling), _value(cover, weight, start))


def _narrow(
    cover: csc_matrix, weight: np.ndarray, start: np.ndarray, deadline: float, rounds: int = 400
) -> tuple[float, np.ndarray, np.ndarray]:
    """Batas atas Lagrange, kandidat yang masih mungkin menang, dan jawaban terbaik sejauh ini.

    Setiap wilayah diberi harga. Batas atasnya adalah sisa nilai wilayah ditambah jumlah harga
    di jangkauan `count` lokasi termahal. Harga digeser berulang supaya batasnya serendah mungkin.
    """
    count, lowest = len(start), _value(cover, weight, start)
    price = _first_price(cover, weight, start)
    alive = np.arange(cover.shape[1])
    rows, columns = cover.tocsr(), cover.T.tocsr()
    best, best_price, pace, still = np.inf, price, 1.0, 0
    direction = np.zeros_like(price)
    for turn in range(rounds):
        score = columns @ price
        top = np.argpartition(-score, count - 1)[:count]
        if turn % 25 == 24:  # lokasi termahal sering menjadi bibit jawaban yang lebih baik
            pause = min(deadline, monotonic() + 1)
            other = _swap(cover, weight, alive[top], pause, rounds=3)
            if (reached := _value(cover, weight, other)) > lowest:
                start, lowest = other, reached
        value = float((weight - price).sum() + score[top].sum())
        if value < best - 1e-7 * lowest:
            best, best_price, still = value, price, 0
            left = value + score - score[top].min() >= lowest * (1 - 1e-9)
            if left.sum() < 0.7 * len(alive):
                alive, columns = alive[left], columns[left]
                rows = columns.T.tocsr()
                if len(alive) <= count:
                    break
                continue
        else:
            still += 1
            if still == 10:
                pace, still, price = pace * 0.6, 0, best_price
                direction[:] = 0
                continue
        if best - lowest <= 1e-7 * lowest or pace < 5e-3 or monotonic() > deadline:
            break
        opened = np.zeros(len(alive))
        opened[top] = 1
        direction = rows @ opened - (price < weight) + 0.6 * direction
        # Harga yang sudah mentok tidak ikut menentukan panjang langkah.
        stuck = ((price <= 0) & (direction > 0)) | ((price >= weight) & (direction < 0))
        move = np.where(stuck, 0, direction)
        norm = float(move @ move)
        if not norm:
            break
        price = np.clip(price - pace * (value - lowest) / norm * move, 0, weight)
    return best, np.union1d(alive, start), start


def _first_price(cover: csc_matrix, weight: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Harga awal dari jawaban bertahap: lokasi terpilih dibuat setara dengan yang terlemah."""
    owner = np.full(len(weight), -1)
    gain = np.zeros(len(start))
    for slot, site in enumerate(start):
        own = cover.indices[cover.indptr[site] : cover.indptr[site + 1]]
        fresh = own[owner[own] < 0]
        owner[fresh] = slot
        gain[slot] = weight[fresh].sum()
    scale = np.where(gain > 0, gain.min() / np.maximum(gain, 1e-12), 0)
    return np.where(owner < 0, weight, weight * scale[owner])


def _integer(
    cover: csc_matrix, weight: np.ndarray, count: int, time_limit: float
) -> tuple[np.ndarray | None, float]:
    """Jawaban pasti untuk kandidat yang tersisa. Wilayah berpola sama digabung lebih dulu."""
    table = cover.tocsr()
    table.sort_indices()
    groups: dict[bytes, int] = {}
    first, total = [], []
    for area in range(table.shape[0]):
        own = table.indices[table.indptr[area] : table.indptr[area + 1]]
        if not len(own):
            continue
        spot = groups.setdefault(own.tobytes(), len(groups))
        if spot == len(first):
            first.append(area)
            total.append(0.0)
        total[spot] += weight[area]
    cover, weight = table[first].tocsc(), np.array(total)
    areas, sites = cover.shape
    rows = vstack(
        [
            hstack([-cover, eye(areas)]),
            csr_matrix(np.r_[np.ones(sites), np.zeros(areas)]),
        ],
        format="csc",
    )
    result = milp(
        c=np.r_[np.zeros(sites), -weight],
        constraints=LinearConstraint(rows, -np.inf, np.r_[np.zeros(areas), count]),
        bounds=Bounds(0, 1),
        integrality=np.r_[np.ones(sites), np.zeros(areas)],
        options={"time_limit": time_limit, "mip_rel_gap": 1e-5},
    )
    bound = float(weight.sum())
    if result.mip_dual_bound is not None and np.isfinite(result.mip_dual_bound):
        bound = min(bound, -float(result.mip_dual_bound))
    picked = None if result.x is None else np.flatnonzero(result.x[:sites] > 0.5)
    return picked, bound


def _ordered(cover, weight, required, picked, base, bound) -> Choice:
    """Mengurutkan lokasi: yang wajib lebih dulu, lalu menurut tambahan jangkauannya."""
    order = _greedy(cover[:, picked].tocsc(), weight, len(picked)) if len(picked) else picked
    rest = np.setdiff1d(np.arange(len(picked)), order)
    sequence = np.r_[order, rest].astype(int)
    seen = np.zeros(len(weight), dtype=bool)
    gains = []
    for site in picked[sequence]:
        own = cover.indices[cover.indptr[site] : cover.indptr[site + 1]]
        gains.append(float(weight[own][~seen[own]].sum()))
        seen[own] = True
    first = np.zeros(len(required))
    if len(required):
        first[0] = base
    gains = np.r_[first, gains]
    return Choice(np.r_[required, picked[sequence]].astype(int), gains, float(gains.sum()), bound)
