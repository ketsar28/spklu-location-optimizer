import math

import pytest

from spklu.costs import Assumptions, evaluate
from spklu.errors import SpkluError

SIMPLE = {
    "ports": 1, "port_kw": 100, "cost_per_port": 100_000, "utilization": 0.25, "average_kw": 50,
    "price_kwh": 0.5, "energy_cost_kwh": 0.1, "efficiency": 1, "demand_charge_kw": 0,
    "upkeep_per_port": 0, "fee_share": 0, "growth": 0, "discount_rate": 0, "years": 5,
}  # fmt: skip


def test_hitungan_tangan():
    # 50 kW x 8760 jam x 25% = 109.500 kWh. Untung 0,4 dolar per kWh = 43.800 per tahun.
    result = evaluate(Assumptions(**SIMPLE))
    assert result.energy_kwh == pytest.approx(109_500)
    assert result.yearly == pytest.approx([43_800] * 5)
    assert result.payback_years == pytest.approx(100_000 / 43_800)
    assert result.present_value == pytest.approx(5 * 43_800 - 100_000)


def test_titik_impas_membuat_saldo_akhir_nol():
    need = evaluate(Assumptions(**SIMPLE)).break_even_utilization
    result = evaluate(Assumptions(**SIMPLE | {"utilization": need}))
    assert result.cumulative[-1] == pytest.approx(0, abs=1e-6)


def test_hibah_mengurangi_modal():
    assert evaluate(Assumptions(**SIMPLE | {"grant_share": 0.8})).investment == pytest.approx(
        20_000
    )


def test_pemakaian_tidak_melewati_batas():
    values = SIMPLE | {"growth": 1.0, "max_utilization": 0.4, "years": 6}
    result = evaluate(Assumptions(**values))
    assert result.yearly[-1] == pytest.approx(43_800 * 0.4 / 0.25)


def test_harga_di_bawah_modal_listrik_tidak_pernah_impas():
    result = evaluate(Assumptions(**SIMPLE | {"price_kwh": 0.05}))
    assert result.payback_years is None
    assert result.break_even_utilization is None


@pytest.mark.parametrize(
    "wrong",
    [{"ports": 0}, {"price_kwh": -1}, {"utilization": 1.2}, {"efficiency": 0},
     {"average_kw": 200}, {"years": 0}, {"price_kwh": math.nan}],
)  # fmt: skip
def test_nilai_mustahil_ditolak(wrong):
    with pytest.raises(SpkluError):
        Assumptions(**SIMPLE | wrong)
