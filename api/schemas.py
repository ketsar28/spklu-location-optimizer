"""Bentuk permintaan dan jawaban API."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

ZipCode = Annotated[str, Field(pattern=r"^\d{5}$", examples=["90012"])]
StateCode = Annotated[str, Field(pattern=r"^[A-Z]{2}$", examples=["CA"])]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Candidate(Strict):
    name: str = Field(min_length=1, max_length=80)
    latitude: float = Field(ge=17, le=72)
    longitude: float = Field(ge=-180, le=-64)


class PlanRequest(Strict):
    sites: int = Field(50, ge=1, le=200)
    radius_km: float = Field(10, ge=2, le=50)
    goal: Literal["kekurangan", "penduduk", "cepat"] = "kekurangan"
    states: list[StateCode] = Field([], max_length=51)
    growth: float = Field(0, ge=0, le=5)
    required: list[str] = Field([], max_length=200)
    excluded: list[str] = Field([], max_length=500)
    candidates: list[Candidate] = Field([], max_length=2000)


class Site(BaseModel):
    order: int
    zip: str
    city: str
    state: str
    latitude: float
    longitude: float
    gain: float
    share: float
    population: int
    need: float
    ports: int
    fast_km: float


class PlanResponse(BaseModel):
    sites: list[Site]
    reached: float
    total: float
    reached_share: float
    max_gap: float = Field(description="Jarak terjauh dari jawaban terbaik. 0 berarti terbukti.")
    simple_choice: float = Field(description="Hasil bila memilih nilai tertinggi satu per satu")


class AreaResponse(BaseModel):
    zip: str
    city: str
    state: str
    latitude: float
    longitude: float
    population: int
    jobs: int
    need: float
    ports: int
    need_near: float
    ports_near: float
    fast_near: float
    unmet_share: float
    factors: dict[str, float]


class WhatIfRequest(Strict):
    population: int | None = Field(None, ge=0, le=200_000)
    jobs: int | None = Field(None, ge=0, le=300_000)
    businesses: int | None = Field(None, ge=0, le=10_000)
    degree_share: float | None = Field(None, ge=0, le=1)
    apartment_share: float | None = Field(None, ge=0, le=1)
    electric_growth: float | None = Field(None, ge=0, le=10)


class WhatIfResponse(BaseModel):
    zip: str
    before: float
    after: float
    factors: dict[str, float]


class CostRequest(Strict):
    ports: int = Field(8, ge=1, le=200)
    port_kw: float = Field(150, gt=0, le=1000)
    cost_per_port: float = Field(178_000, ge=0, le=2_000_000)
    grant_share: float = Field(0, ge=0, le=1)
    utilization: float = Field(0.16, ge=0, le=1)
    average_kw: float = Field(60, gt=0, le=1000)
    price_kwh: float = Field(0.49, ge=0, le=5)
    energy_cost_kwh: float = Field(0.145, ge=0, le=5)
    efficiency: float = Field(0.92, gt=0, le=1)
    demand_charge_kw: float = Field(15, ge=0, le=200)
    peak_share: float = Field(0.5, ge=0, le=1)
    upkeep_per_port: float = Field(4_000, ge=0, le=200_000)
    fee_share: float = Field(0.03, ge=0, le=1)
    growth: float = Field(0.05, ge=0, le=1)
    max_utilization: float = Field(0.35, ge=0, le=1)
    discount_rate: float = Field(0.08, ge=0, le=1)
    years: int = Field(10, ge=1, le=30)


class CostResponse(BaseModel):
    investment: float
    yearly: list[float]
    cumulative: list[float]
    payback_years: float | None
    present_value: float
    energy_kwh: float
    revenue: float
    running_cost: float
    break_even_utilization: float | None


class NetworkResponse(BaseModel):
    stations: int
    ports: int
    fast_ports: int
    states: int
    growth: list[dict[str, int]]
    networks: dict[str, int]
    data_date: str
