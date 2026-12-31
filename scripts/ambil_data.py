"""Mengunduh data publik terbaru dan menyusunnya menjadi berkas ringkas di folder data/.

    python scripts/ambil_data.py            # unduh yang belum ada, lalu susun
    python scripts/ambil_data.py --ulang    # unduh semuanya lagi
    python scripts/ambil_data.py --stasiun berkas.csv    # stasiun dari berkas AFDC sendiri

Sumber:
- Stasiun pengisian: National Laboratory of the Rockies (AFDC), diperbarui setiap hari.
- Penduduk, pendapatan, kendaraan, hunian, pendidikan: sensus ACS 5 tahunan 2024.
- Jumlah pekerja per kode pos: ZIP Codes Business Patterns 2022.
- Luas dan titik tengah wilayah: Census Gazetteer 2024.
- Titik tengah penduduk per tract dan kaitan tract dengan kode pos: Census 2020.
- Mobil listrik terdaftar per negara bagian: AFDC.
- Garis batas negara bagian untuk gambar di Beranda: Census Bureau 2023.

Kunci API bawaan (DEMO_KEY) cukup untuk beberapa unduhan sehari. Untuk lebih sering, daftar
gratis di https://developer.nlr.gov/signup/ lalu isi variabel lingkungan NLR_API_KEY.
"""

import argparse
import gzip
import html
import io
import json
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data-mentah"
OUT = ROOT / "data"

CENSUS = "https://www2.census.gov"
ACS = f"{CENSUS}/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData"
STATIONS = "https://developer.nlr.gov/api/alt-fuel-stations/v1.csv"
QUERY = "fuel_type=ELEC&country=US&status=E"
FILES = {
    "jumlah-stasiun.json": f"{STATIONS.replace('.csv', '.json')}?{QUERY}&limit=1",
    "stasiun.csv": f"{STATIONS}?{QUERY}&limit=all",
    "wilayah.zip": f"{CENSUS}/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/"
    "2024_Gaz_zcta_national.zip",
    "pekerja.zip": f"{CENSUS}/programs-surveys/cbp/datasets/2022/zbp22totals.zip",
    "batas.zip": f"{CENSUS}/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip",
    "kaitan.txt": f"{CENSUS}/geo/docs/maps-data/data/rel2020/zcta520/"
    "tab20_zcta520_tract20_natl.txt",
    "titik-penduduk.txt": f"{CENSUS}/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR.txt",
    "kendaraan.html": "https://afdc.energy.gov/vehicle-registration",
    **{
        f"{table}.dat": f"{ACS}/acsdt5y2024-{table}.dat"
        for table in ("b01003", "b19013", "b25044", "b25024", "b15003")
    },
}
# Awalan kode pos Puerto Rico, Kepulauan Virgin, dan Guam. Data pekerjanya tidak tersedia.
# Nama jaringan yang ditulis kapital semua, kecuali singkatan dan merek yang memang begitu.
SHOUTED = r"\b(?!EV|SWTCH|IONNA|FPLEV)[A-Z]{4,}\b"
TERRITORIES = ("006", "007", "008", "009", "969")
STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
    "VT", "VA", "WA", "WV", "WI", "WY",
]  # fmt: skip
STATE_NAMES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "District of Columbia", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois",
    "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts",
    "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota",
    "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina",
    "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
    "West Virginia", "Wisconsin", "Wyoming",
]  # fmt: skip


def download(name: str, again: bool) -> None:
    """Menyimpan satu berkas. Tabel sensus disaring sambil mengalir, hanya baris kode pos."""
    target = RAW / name
    if target.exists() and target.stat().st_size and not again:
        return
    url = FILES[name]
    headers = {"User-Agent": "Mozilla/5.0"}
    if url.startswith(STATIONS[:-4]):
        headers["X-Api-Key"] = os.environ.get("NLR_API_KEY", "DEMO_KEY")
        headers["Accept-Encoding"] = "gzip"
    print(f"mengunduh {name}", flush=True)
    request = urllib.request.Request(url, headers=headers)
    partial = target.with_suffix(".sebagian")
    with urllib.request.urlopen(request, timeout=300) as reply, partial.open("wb") as file:
        if reply.headers.get("Content-Encoding") == "gzip":
            reply = gzip.GzipFile(fileobj=reply)
        if name.endswith(".dat"):
            file.writelines(line for line in reply if line.startswith((b"GEO_ID", b"860Z200US")))
        else:
            while chunk := reply.read(1 << 20):
                file.write(chunk)
    partial.replace(target)


def census(table: str) -> pd.DataFrame:
    """Tabel sensus dengan kode pos sebagai indeks. Nilai negatif berarti tidak diketahui."""
    frame = pd.read_csv(RAW / f"{table}.dat", sep="|", dtype={"GEO_ID": str})
    frame.index = pd.Index(frame.pop("GEO_ID").str[-5:], name="zip")
    frame = frame[[column for column in frame if "_E" in column]]
    frame.columns = [int(column.split("_E")[1]) for column in frame]
    return frame.apply(pd.to_numeric, errors="coerce").where(lambda value: value >= 0)


def electric_cars() -> pd.Series:
    """Mobil listrik dan plug-in hybrid terdaftar per negara bagian."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", (RAW / "kendaraan.html").read_text("utf-8")))
    text = re.sub(r"\s+", " ", text)
    counts = {}
    for code, name in zip(STATES, STATE_NAMES, strict=True):
        found = re.search(rf"(?<!West ){name} ([\d,]+) ([\d,]+) [\d,]+ [\d,]+", text)
        if not found:
            raise SystemExit(f"Mobil listrik untuk {name} tidak ditemukan di halaman AFDC")
        counts[code] = sum(int(part.replace(",", "")) for part in found.groups())
    return pd.Series(counts, name="electric_cars")


def stations() -> pd.DataFrame:
    raw = pd.read_csv(RAW / "stasiun.csv", dtype={"ZIP": str}, low_memory=False)
    # Unduhan yang terputus tetap terbaca sebagai CSV, jadi jumlah barisnya selalu dicocokkan.
    count = RAW / "jumlah-stasiun.json"
    if count.exists():
        expected = json.loads(count.read_text("utf-8"))["total_results"]
        if len(raw) < 0.99 * expected:
            raise SystemExit(f"Baru {len(raw):,} dari {expected:,} stasiun terunduh. Coba lagi.")
    raw = raw[(raw["Fuel Type Code"] == "ELEC") & (raw["Status Code"] == "E")]
    raw = raw[raw["Country"].eq("US") & raw["State"].isin(STATES)]
    network = raw["EV Network"].fillna("Non-Networked").replace("Non-Networked", "Tanpa jaringan")
    network = network.str.replace(" Network", "").str.replace("_", " ")
    network = network.str.replace(SHOUTED, lambda word: word[0].capitalize(), regex=True)
    frame = pd.DataFrame(
        {
            "id": raw["ID"].astype("int64"),
            "name": raw["Station Name"].fillna("Tanpa nama").str.strip(),
            "address": raw["Street Address"].fillna("").str.strip(),
            "city": raw["City"].fillna("").str.strip(),
            "state": raw["State"],
            "zip": raw["ZIP"].fillna("").str.extract(r"^(\d{5})", expand=False).fillna(""),
            "latitude": raw["Latitude"].astype("float32"),
            "longitude": raw["Longitude"].astype("float32"),
            "network": network,
            "facility": raw["Facility Type"].fillna(""),
            "public": raw["Access Code"].eq("public"),
            "level2": raw["EV Level2 EVSE Num"].fillna(0).astype("int32"),
            "fast": raw["EV DC Fast Count"].fillna(0).astype("int32"),
            "opened": pd.to_datetime(raw["Open Date"], errors="coerce"),
        }
    )
    frame = frame[frame["latitude"].between(17, 72) & frame["longitude"].between(-180, -65)]
    for column in ("city", "state", "network", "facility"):
        frame[column] = frame[column].astype("category")
    return frame.drop_duplicates("id").sort_values("id").reset_index(drop=True)


def population_centres(place: pd.DataFrame) -> pd.DataFrame:
    """Memindahkan titik tengah setiap kode pos ke tempat penduduknya berkumpul.

    Titik tengah wilayah yang luas sering jatuh di gurun atau hutan, jauh dari permukimannya.
    Titik penduduk hanya tersedia per tract, jadi setiap kode pos memakai rata-rata tract yang
    bersinggungan dengannya. Bila hanya sebagian kecil tract masuk ke kode pos, titiknya ditarik
    ke tengah kode pos, karena penduduk tract itu mungkin tinggal di kode pos sebelah.
    """
    people = pd.read_csv(
        RAW / "titik-penduduk.txt",
        encoding="utf-8-sig",
        dtype={"STATEFP": str, "COUNTYFP": str, "TRACTCE": str},
    )
    people.index = people["STATEFP"] + people["COUNTYFP"] + people["TRACTCE"]
    link = pd.read_csv(
        RAW / "kaitan.txt",
        sep="|",
        encoding="utf-8-sig",
        usecols=["GEOID_ZCTA5_20", "GEOID_TRACT_20", "AREALAND_TRACT_20", "AREALAND_PART"],
        dtype={"GEOID_ZCTA5_20": str, "GEOID_TRACT_20": str},
    ).dropna(subset="GEOID_ZCTA5_20")
    link = link.join(people[["POPULATION", "LATITUDE", "LONGITUDE"]], on="GEOID_TRACT_20")
    link = link.join(place, on="GEOID_ZCTA5_20").dropna()
    inside = (link["AREALAND_PART"] / link["AREALAND_TRACT_20"].clip(lower=1)).clip(0, 1)
    weight = inside * link["POPULATION"]
    total = weight.groupby(link["GEOID_ZCTA5_20"]).sum()
    centre = pd.DataFrame(
        {
            column: ((inside * link[source] + (1 - inside) * link[column]) * weight)
            .groupby(link["GEOID_ZCTA5_20"])
            .sum()
            / total.where(total > 0)
            for column, source in (("latitude", "LATITUDE"), ("longitude", "LONGITUDE"))
        }
    )
    return centre.reindex(place.index).fillna(place).round(6)


def areas(points: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per kode pos: letak, ciri penduduk, dan nama kota terdekat."""
    with zipfile.ZipFile(RAW / "wilayah.zip") as archive:
        text = archive.read(archive.namelist()[0]).decode("utf-8")
    separator = "|" if "|" in text.splitlines()[0] else "\t"
    place = pd.read_csv(io.StringIO(text), sep=separator, dtype={"GEOID": str})
    place.columns = place.columns.str.strip()
    place = place.set_index("GEOID")
    frame = pd.DataFrame(
        {
            "latitude": place["INTPTLAT"],
            "longitude": place["INTPTLONG"],
            "land_km2": place["ALAND"] / 1e6,
        }
    )
    frame.index.name = "zip"
    spots = ["latitude", "longitude"]
    frame[spots] = population_centres(frame[spots])

    with zipfile.ZipFile(RAW / "pekerja.zip") as archive:
        work = pd.read_csv(archive.open(archive.namelist()[0]), dtype=str, encoding="latin-1")
    work.columns = work.columns.str.lower()
    work = work.drop_duplicates("zip").set_index("zip")

    cars, homes = census("b25044"), census("b25024")
    school = census("b15003")
    frame["population"] = census("b01003")[1]
    frame["income"] = census("b19013")[1]
    frame["jobs"] = pd.to_numeric(work["emp"], errors="coerce")
    frame["businesses"] = pd.to_numeric(work["est"], errors="coerce")
    # Jumlah kendaraan: rumah tangga dengan 1, 2, 3, 4, dan 5 kendaraan atau lebih.
    owned = sum(
        cars[column + offset] * n for n in range(1, 6) for column, offset in ((3, n), (10, n))
    )
    frame["vehicles"] = owned
    frame["apartment_share"] = homes[[7, 8, 9]].sum(axis=1) / homes[1]
    frame["degree_share"] = school[[22, 23, 24, 25]].sum(axis=1) / school[1]

    frame["state"] = work["stabbr"].str.upper()
    frame["city"] = work["city"].str.title()
    # Kode pos tanpa keterangan memakai milik stasiun di sana, atau tetangga terdekatnya.
    known = points[points["zip"] != ""].groupby("zip", observed=True)["state"]
    frame["state"] = frame["state"].fillna(known.agg(lambda s: s.astype(str).mode().iloc[0]))
    frame = frame[~frame.index.str[:3].isin(TERRITORIES)]
    for column in ("state", "city"):
        frame[column] = fill_from_neighbour(frame, column)
    frame = frame[frame["state"].isin(STATES)]
    for column in ("population", "jobs", "businesses", "vehicles"):
        frame[column] = frame[column].fillna(0).round().astype("int32")
    for column in ("income", "apartment_share", "degree_share", "land_km2"):
        frame[column] = frame[column].astype("float32")
    frame["state"] = frame["state"].astype("category")
    return frame.sort_index().reset_index()


def fill_from_neighbour(frame: pd.DataFrame, column: str) -> pd.Series:
    known = frame[column].notna()
    tree = cKDTree(frame.loc[known, ["latitude", "longitude"]])
    _, near = tree.query(frame.loc[~known, ["latitude", "longitude"]])
    filled = frame[column].copy()
    filled[~known] = frame.loc[known, column].to_numpy()[near]
    return filled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ulang", action="store_true", help="unduh lagi walau sudah ada")
    parser.add_argument("--stasiun", help="pakai berkas CSV dari AFDC yang sudah diunduh sendiri")
    again = parser.parse_args().ulang
    RAW.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    own = parser.parse_args().stasiun
    for name in FILES:
        if not (own and "stasiun" in name):
            download(name, again)
    if own:
        (RAW / "jumlah-stasiun.json").unlink(missing_ok=True)
        if Path(own).resolve() != (RAW / "stasiun.csv").resolve():
            shutil.copy(own, RAW / "stasiun.csv")

    points = stations()
    place = areas(points)
    points.to_parquet(OUT / "stasiun.parquet", compression="zstd", index=False)
    place.to_parquet(OUT / "wilayah.parquet", compression="zstd", index=False)
    taken = pd.read_csv(RAW / "stasiun.csv", usecols=["Updated At"])["Updated At"].max()[:10]
    info = {
        "diambil": taken,
        "stasiun": len(points),
        "stasiun_umum": int(points["public"].sum()),
        "wilayah": len(place),
        "mobil_listrik": {code: int(value) for code, value in electric_cars().items()},
    }
    (OUT / "keterangan.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(f"{len(points):,} stasiun dan {len(place):,} wilayah tersimpan di {OUT}")
    print(place.describe().T[["count", "mean", "50%", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
