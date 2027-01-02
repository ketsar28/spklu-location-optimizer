"""Hasil rencana sebagai CSV dan GeoJSON."""

import json

import pandas as pd

from .planning import Plan

COLUMNS = {
    "order": "urutan",
    "zip": "lokasi",
    "city": "kota",
    "state": "negara_bagian",
    "latitude": "latitude",
    "longitude": "longitude",
    "gain": "tambahan_terjangkau",
    "share": "jangkauan_kumulatif",
    "population": "penduduk_dalam_jangkauan",
    "need": "kebutuhan_colokan",
    "ports": "colokan_sudah_ada",
    "fast_km": "km_ke_pengisian_cepat",
}


def _safe(value):
    """Teks yang diawali tanda rumus diberi kutip supaya tidak dijalankan oleh Excel."""
    text = str(value)
    return "'" + text if text[:1] in "=+-@\t\r\n＝＋－＠" else text


def table(plan: Plan) -> pd.DataFrame:
    frame = plan.sites[list(COLUMNS)].rename(columns=COLUMNS)
    digits = {"latitude": 5, "longitude": 5, "jangkauan_kumulatif": 4, "km_ke_pengisian_cepat": 1}
    digits |= dict.fromkeys(("tambahan_terjangkau", "kebutuhan_colokan"), 1)
    return frame.round(digits)


def to_csv(plan: Plan) -> str:
    frame = table(plan)
    for column in ("lokasi", "kota"):
        frame[column] = frame[column].map(_safe)
    return frame.to_csv(index=False, lineterminator="\n")


def to_geojson(plan: Plan) -> str:
    """Bisa dibuka di QGIS, geojson.io, atau Google My Maps."""
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]},
            "properties": {k: v for k, v in row.items() if k not in ("latitude", "longitude")},
        }
        for row in json.loads(table(plan).to_json(orient="records"))
    ]
    return json.dumps(
        {"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=1
    )
