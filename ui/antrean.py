"""Pembagian tenaga server, supaya satu alamat tidak bisa menghabiskan jatah pengunjung lain."""

import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import monotonic

from spklu.errors import SpkluError


class Gate:
    """Satu orang dalam satu waktu, dan giliran diserahkan langsung ke penunggu terdepan.

    Semaphore bawaan Python tidak dipakai karena pendatang baru bisa menyerobot saat giliran
    dilepas.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._busy = False
        self._tickets: deque[threading.Event] = deque()

    @contextmanager
    def hold(self, limit: float) -> Iterator[None]:
        """Menunggu sampai waktu `limit` menurut monotonic()."""
        if not self._enter(max(0, limit - monotonic())):
            raise SpkluError("Server sedang ramai. Coba lagi sebentar lagi.")
        try:
            yield
        finally:
            self._leave()

    def _enter(self, patience: float) -> bool:
        with self._lock:
            if not self._busy:
                self._busy = True
                return True
            ticket = threading.Event()
            self._tickets.append(ticket)
        if ticket.wait(patience):
            return True
        with self._lock:
            if ticket.is_set():  # gilirannya datang tepat saat waktunya habis
                return True
            self._tickets.remove(ticket)
            return False

    def _leave(self) -> None:
        with self._lock:
            if self._tickets:
                self._tickets.popleft().set()
            else:
                self._busy = False


class Queue:
    """Satu perhitungan besar dalam satu waktu, dengan jatah untuk setiap alamat.

    Setiap alamat mengantre di barisnya sendiri dulu, lalu hanya yang terdepan ikut antrean umum.
    Jadi pengunjung lain paling lama menunggu satu perhitungan dari alamat yang membanjiri server.

    Alamat kosong berarti aplikasi berjalan tanpa nginx, misalnya di komputer sendiri. Jatah per
    alamat tidak berlaku di sana, tetapi perhitungannya tetap bergantian.
    """

    def __init__(
        self,
        *,
        patience: float = 45,  # detik menunggu giliran
        waiting: int = 6,  # perhitungan yang boleh antre di satu alamat
        budget: float = 90,  # detik perhitungan dalam satu jendela
        window: float = 300,
        visits: int = 80,  # halaman yang dihitung ulang dalam satu jendela pendek
        visit_window: float = 10,
        clock: Callable[[], float] = monotonic,
    ):
        self.patience, self.waiting = patience, waiting
        self.budget, self.window = budget, window
        self.visits, self.visit_window = visits, visit_window
        self._clock = clock
        self._turn = Gate()
        self._lock = threading.Lock()
        self._lines: dict[str, list] = {}  # alamat: [jumlah yang antre, giliran di alamat itu]
        self._spent: dict[str, deque] = {}
        self._seen: dict[str, deque] = {}

    def visit(self, address: str) -> bool:
        """Mencatat satu pemuatan halaman. False bila alamat itu sudah terlalu sering."""
        if not address:
            return True
        with self._lock:
            now = self._clock()
            self._forget(self._seen, now - self.visit_window)
            times = self._seen.setdefault(address, deque())
            if len(times) >= self.visits:
                return False
            times.append((now, 1))
            return True

    @contextmanager
    def turn(self, address: str) -> Iterator[None]:
        """Menunggu giliran menghitung. SpkluError bila jatahnya habis atau antreannya panjang."""
        line = self._enter(address)
        try:
            limit = monotonic() + self.patience
            with line.hold(limit), self._turn.hold(limit):
                start = self._clock()
                try:
                    yield
                finally:
                    self._record(address, start)
        finally:
            self._leave(address)

    def _enter(self, address: str) -> Gate:
        if not address:
            return Gate()
        with self._lock:
            self._forget(self._spent, self._clock() - self.window)
            used = sum(cost for _, cost in self._spent.get(address, ()))
            waiting, line = self._lines.get(address) or (0, Gate())
            if used >= self.budget or waiting >= self.waiting:
                raise SpkluError(
                    "Terlalu banyak perhitungan dari jaringan Anda. Tunggu beberapa menit."
                )
            self._lines[address] = [waiting + 1, line]
            return line

    def _leave(self, address: str) -> None:
        if not address:
            return
        with self._lock:
            self._lines[address][0] -= 1
            if not self._lines[address][0]:
                del self._lines[address]

    def _record(self, address: str, start: float) -> None:
        if not address:
            return
        with self._lock:
            now = self._clock()
            self._spent.setdefault(address, deque()).append((now, now - start))

    @staticmethod
    def _forget(book: dict[str, deque], before: float) -> None:
        """Membuang catatan lama, supaya daftar alamatnya tidak terus membesar."""
        for address, notes in list(book.items()):
            while notes and notes[0][0] <= before:
                notes.popleft()
            if not notes:
                del book[address]
