"""REST API. Jalankan dengan: uvicorn api.main:app --port 8000"""

from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from spklu import costs, network, planning
from spklu.data import STATE_NAMES, about
from spklu.demand import features, model, what_if
from spklu.errors import SpkluError

from .schemas import (
    AreaResponse,
    CostRequest,
    CostResponse,
    NetworkResponse,
    PlanRequest,
    PlanResponse,
    WhatIfRequest,
    WhatIfResponse,
)

NEAR = ["population_near", "jobs_near"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    planning.supply(10)  # data disiapkan sekali supaya permintaan pertama tidak lambat
    yield


app = FastAPI(
    title="SPKLU Optimizer API",
    version="2.4.0",
    description="Kebutuhan, pemilihan lokasi, dan hitungan biaya SPKLU di Amerika Serikat.",
    lifespan=lifespan,
)


@app.exception_handler(SpkluError)
async def domain_error(_: Request, error: SpkluError) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=422)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
    # Nilai masukan tidak dikirim balik, karena NaN tidak bisa ditulis sebagai JSON.
    detail = [
        {"field": ".".join(str(part) for part in item["loc"][1:]), "message": item["msg"]}
        for item in error.errors()
    ]
    return JSONResponse({"detail": detail}, status_code=422)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "data_date": about()["diambil"]}


@app.get("/v1/states")
def states() -> dict[str, str]:
    return STATE_NAMES


@app.post("/v1/plan", response_model=PlanResponse)
def plan(request: PlanRequest):
    """Memilih lokasi yang menjangkau kebutuhan paling banyak."""
    settings = planning.Settings(
        sites=request.sites,
        radius_km=request.radius_km,
        goal=request.goal,
        states=tuple(request.states),
        growth=request.growth,
        required=tuple(request.required),
        excluded=tuple(request.excluded),
        custom=tuple((c.name, c.latitude, c.longitude) for c in request.candidates),
    )
    result = planning.make_plan(settings)
    return {
        "sites": result.sites.to_dict("records"),
        "reached": result.reached,
        "total": result.total,
        "reached_share": result.reached / result.total,
        "max_gap": result.gap,
        "simple_choice": result.simple,
    }


def _factors(area) -> dict[str, float]:
    row = area.to_frame().T
    return model().explain(features(row, row[NEAR], [area["electric"]]))


@app.get("/v1/areas/{code}", response_model=AreaResponse)
def area(code: str, radius_km: float = Query(10, ge=2, le=50)):
    """Kebutuhan, colokan yang ada, dan alasan perkiraannya untuk satu kode pos."""
    found = planning.find_area(code)
    around = planning.supply(radius_km).loc[found.name]
    return {
        **found.to_dict(),
        **around.to_dict(),
        "unmet_share": planning.unmet(radius_km).loc[found.name, "share"],
        "factors": _factors(found),
    }


@app.post("/v1/areas/{code}/what-if", response_model=WhatIfResponse)
def change_area(code: str, request: WhatIfRequest):
    """Menghitung ulang kebutuhan bila ciri wilayahnya berubah."""
    found = planning.find_area(code)
    changes = request.model_dump(exclude_none=True)
    result = what_if(found, found[NEAR], found["electric"], **changes)
    return {
        "zip": found["zip"],
        "before": found["need"],
        "after": result["need"],
        "factors": result["factors"],
    }


@app.post("/v1/cost", response_model=CostResponse)
def cost(request: CostRequest):
    """Biaya, arus kas, balik modal, dan pemakaian minimal satu lokasi."""
    return asdict(costs.evaluate(costs.Assumptions(**request.model_dump())))


@app.get("/v1/stations/summary", response_model=NetworkResponse)
def station_summary(
    state: Annotated[list[str], Query(max_length=51)] = [],  # noqa: B006
    kind: Annotated[str, Query(max_length=10)] = "semua",
):
    """Ringkasan stasiun umum yang beroperasi."""
    if unknown := set(state) - set(STATE_NAMES):
        raise SpkluError(f"Negara bagian tidak dikenal: {', '.join(sorted(unknown))}.")
    points = network.pick(states=tuple(state), kind=kind)
    return {
        "stations": len(points),
        "ports": int((points["level2"] + points["fast"]).sum()),
        "fast_ports": int(points["fast"].sum()),
        "states": int(points["state"].nunique()),
        "growth": network.growth(points).astype(int).to_dict("records"),
        "networks": {k: int(v) for k, v in network.share_by(points, "network").items()},
        "data_date": about()["diambil"],
    }
