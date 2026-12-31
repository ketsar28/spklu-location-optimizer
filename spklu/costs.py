"""Perhitungan kelayakan satu lokasi: biaya bangun, arus kas, balik modal, dan titik impas."""

from dataclasses import dataclass, fields

from .errors import SpkluError

HOURS_PER_YEAR = 8760


@dataclass(frozen=True)
class Assumptions:
    """Asumsi satu lokasi dalam dolar AS. Asal nilai bawaannya ada di docs/05-kelayakan.md."""

    ports: int = 8
    port_kw: float = 150
    cost_per_port: float = 178_000
    grant_share: float = 0.0
    utilization: float = 0.16  # bagian waktu colokan sedang dipakai
    average_kw: float = 60  # daya rata-rata saat mengisi, lebih rendah dari daya terpasang
    price_kwh: float = 0.49
    energy_cost_kwh: float = 0.145
    efficiency: float = 0.92  # listrik yang sampai ke mobil dibanding yang dibeli
    demand_charge_kw: float = 15  # biaya beban puncak per kW per bulan
    peak_share: float = 0.5  # beban puncak dibanding daya terpasang
    upkeep_per_port: float = 4_000  # perawatan, internet, dan sewa per tahun
    fee_share: float = 0.03  # potongan pembayaran
    growth: float = 0.05  # kenaikan pemakaian per tahun
    max_utilization: float = 0.35
    discount_rate: float = 0.08
    years: int = 10

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value != value or value < 0:
                raise SpkluError(f"Nilai {field.name} tidak boleh kosong atau negatif.")
        if self.ports < 1 or not 1 <= self.years <= 30:
            raise SpkluError("Jumlah colokan minimal 1 dan jangka waktu 1 sampai 30 tahun.")
        if self.average_kw > self.port_kw:
            raise SpkluError("Daya rata-rata tidak boleh melebihi daya colokan.")
        if not 0 < self.efficiency <= 1:
            raise SpkluError("Efisiensi harus antara 0 dan 100%.")
        shares = (self.grant_share, self.utilization, self.peak_share, self.fee_share)
        if max(*shares, self.max_utilization) > 1:
            raise SpkluError("Nilai persen tidak boleh lebih dari 100%.")


@dataclass(frozen=True)
class Outcome:
    investment: float
    yearly: tuple[float, ...]  # laba operasi per tahun
    cumulative: tuple[float, ...]  # saldo per akhir tahun, dimulai dari -investment
    payback_years: float | None
    present_value: float
    energy_kwh: float  # listrik terjual pada tahun pertama
    revenue: float
    running_cost: float
    break_even_utilization: float | None


def _year(a: Assumptions, utilization: float) -> tuple[float, float, float]:
    energy = a.ports * a.average_kw * HOURS_PER_YEAR * utilization
    revenue = energy * a.price_kwh
    fixed = a.ports * (a.port_kw * a.peak_share * a.demand_charge_kw * 12 + a.upkeep_per_port)
    cost = energy / a.efficiency * a.energy_cost_kwh + revenue * a.fee_share + fixed
    return energy, revenue, cost


def evaluate(a: Assumptions) -> Outcome:
    investment = a.ports * a.cost_per_port * (1 - a.grant_share)
    energy, revenue, cost = _year(a, a.utilization)
    yearly = []
    ceiling = max(a.max_utilization, a.utilization)
    for year in range(a.years):
        _, income, spent = _year(a, min(ceiling, a.utilization * (1 + a.growth) ** year))
        yearly.append(income - spent)

    balance, cumulative, payback = -investment, [-investment], 0.0 if investment == 0 else None
    for year, profit in enumerate(yearly):
        if payback is None and balance + profit >= 0 and profit > 0:
            payback = year - balance / profit
        balance += profit
        cumulative.append(balance)
    value = -investment + sum(
        profit / (1 + a.discount_rate) ** (year + 1) for year, profit in enumerate(yearly)
    )
    return Outcome(
        investment=investment,
        yearly=tuple(yearly),
        cumulative=tuple(cumulative),
        payback_years=payback,
        present_value=value,
        energy_kwh=energy,
        revenue=revenue,
        running_cost=cost,
        break_even_utilization=_break_even(a, investment),
    )


def _break_even(a: Assumptions, investment: float) -> float | None:
    """Pemakaian tetap yang mengembalikan modal tepat pada akhir jangka waktu."""
    margin = a.price_kwh * (1 - a.fee_share) - a.energy_cost_kwh / a.efficiency
    if margin <= 0 or a.average_kw == 0:
        return None
    _, _, fixed = _year(a, 0)
    needed = (investment / a.years + fixed) / (a.ports * a.average_kw * HOURS_PER_YEAR * margin)
    return needed if needed <= 1 else None
