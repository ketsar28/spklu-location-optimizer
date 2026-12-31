"""Melatih dan menguji model kebutuhan, lalu menyimpannya ke data/model.json.

    python scripts/latih_model.py
    python scripts/latih_model.py --sesudah stasiun-terbaru.csv

Pengujian memakai wilayah yang tidak pernah dilihat model: seluruh kode pos dengan tiga angka depan
yang sama selalu dipisah bersama, supaya tetangga dekat tidak membocorkan jawaban.

Pilihan --sesudah menguji model terhadap stasiun yang baru dibuka setelah data latih diambil.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spklu.data import FOLDER, about, areas, stations
from spklu.demand import FEATURES, electric_cars, electric_share, features, neighbourhood


def ports_per_area(points: pd.DataFrame, zips: pd.Series) -> np.ndarray:
    ports = (points["level2"] + points["fast"]).groupby(points["zip"]).sum()
    return zips.map(ports).fillna(0).to_numpy(float)


def score(actual: np.ndarray, guess: np.ndarray) -> dict[str, float]:
    def deviance(value):
        logs = np.where(actual > 0, actual * np.log(np.maximum(actual, 1e-9) / value), 0)
        return 2 * np.sum(logs - (actual - value))

    guess = np.maximum(guess, 1e-6)
    flat = np.full(len(actual), actual.mean())
    return {
        "dijelaskan": round(1 - deviance(guess) / deviance(flat), 3),
        "r2": round(1 - np.sum((actual - guess) ** 2) / np.sum((actual - flat) ** 2), 3),
        "galat_rata": round(float(np.abs(actual - guess).mean()), 2),
        "urutan": round(float(spearmanr(actual, guess)[0]), 3),
    }


def check_later(path: str, place: pd.DataFrame, guess: np.ndarray, ports: np.ndarray) -> dict:
    """Seberapa banyak colokan baru yang dibuka di 5% wilayah teratas menurut tiap cara."""
    later = pd.read_csv(path, dtype={"ZIP": str}, low_memory=False)
    opened = pd.to_datetime(later["Open Date"], errors="coerce")
    fresh = later[
        later["Access Code"].eq("public")
        & ~later["ID"].isin(stations()["id"])
        & (opened > about()["diambil"])
    ]
    added = fresh["EV Level2 EVSE Num"].fillna(0) + fresh["EV DC Fast Count"].fillna(0)
    new = place["zip"].map(added.groupby(fresh["ZIP"].str[:5]).sum()).fillna(0).to_numpy()
    # Negara bagian tanpa stasiun baru di berkas itu dianggap tidak ikut diunduh.
    inside = place["state"].isin(fresh["State"].unique()).to_numpy()
    top = int(inside.sum() * 0.05)

    def share(value):
        best = np.argsort(-value[inside], kind="stable")[:top]
        return round(float(new[inside][best].sum() / new[inside].sum()), 3)

    return {
        "stasiun_baru": len(fresh),
        "negara_bagian": int(fresh["State"].nunique()),
        "penduduk": share(place["population"].to_numpy(float)),
        "stasiun_yang_ada": share(ports),
        "model": share(guess),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sesudah", help="CSV stasiun AFDC yang lebih baru dari data latih")
    later = parser.parse_args().sesudah

    place, public = areas(), stations()[stations()["public"]]
    inputs = features(place, neighbourhood(place), electric_share(place, electric_cars()))
    ports = ports_per_area(public, place["zip"])
    groups, folds = place["zip"].str[:3], GroupKFold(8)

    people = place["population"].to_numpy(float) + 1
    report = {"sebanding_penduduk": score(ports, people * ports.sum() / people.sum())}
    chosen = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=500))
    guess = cross_val_predict(chosen, inputs, ports, groups=groups, cv=folds)
    report["model"] = score(ports, guess)
    boosted = HistGradientBoostingRegressor(
        loss="poisson", max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=60, l2_regularization=5, random_state=0,
    )  # fmt: skip
    report["boosting"] = score(
        ports, cross_val_predict(boosted, inputs, ports, groups=groups, cv=folds)
    )
    report["wilayah"], report["colokan"] = len(place), int(ports.sum())
    if later:
        report["sesudah"] = check_later(later, place, guess, ports)
    elif (FOLDER / "model.json").exists():
        saved = json.loads((FOLDER / "model.json").read_text("utf-8"))["laporan"]
        if "sesudah" in saved:
            report["sesudah"] = saved["sesudah"]

    chosen.fit(inputs, ports)
    scaler, linear = chosen[0], chosen[-1]
    saved = {
        "masukan": list(FEATURES),
        "rata": scaler.mean_.round(6).tolist(),
        "sebaran": scaler.scale_.round(6).tolist(),
        "bobot": linear.coef_.round(6).tolist(),
        "dasar": round(float(linear.intercept_), 6),
        "laporan": report,
    }
    (FOLDER / "model.json").write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    print(dict(zip(FEATURES, linear.coef_.round(3).tolist(), strict=True)))
    print("perkiraan terbesar", np.sort(chosen.predict(inputs))[-3:].round(1))


if __name__ == "__main__":
    main()
