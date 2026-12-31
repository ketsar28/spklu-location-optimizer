"""Perhitungan yang disimpan sementara, supaya kunjungan berikutnya tidak mengulang."""

import threading

import streamlit as st

from spklu import network
from spklu.planning import Plan, Settings, make_plan

# Satu perhitungan besar dalam satu waktu, supaya memori server kecil tetap cukup.
_TURN = threading.Semaphore(1)


@st.cache_resource(max_entries=48, show_spinner=False)
def plan(settings: Settings) -> Plan:
    with _TURN:
        return make_plan(settings)


@st.cache_resource(max_entries=48, show_spinner=False)
def network_view(states: tuple[str, ...], networks: tuple[str, ...], kind: str, zones: int) -> dict:
    """Semua angka halaman Stasiun untuk satu saringan."""
    points = network.pick(states, networks, kind)
    if points.empty:
        return {"count": 0}
    placed = points[points["facility"].astype(str) != ""]
    return {
        "count": len(points),
        "ports": int((points["level2"] + points["fast"]).sum()),
        "fast": int(points["fast"].sum()),
        "growth": network.growth(points),
        "networks": network.share_by(points, "network"),
        "facilities": network.share_by(placed, "facility"),
        "recorded": len(placed) / len(points),
        "middle": float(points["latitude"].astype(float).mean()),
        "zones": network.zones(points, zones)[1] if zones and len(points) >= zones else None,
    }
