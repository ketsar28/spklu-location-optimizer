"""Ringkasan stasiun langsung dari tabel BigQuery. Opsional, hanya aktif bila kuncinya diisi."""

import re

import pandas as pd

from .errors import SpkluError

TABLE = "personal-480906.raw_spklu_data.clean_fuel_stations"
QUERY = """
SELECT state, fuel_type, COUNT(*) AS stations
FROM `{table}`
WHERE status = 'E'
GROUP BY state, fuel_type
"""


def summary(account: dict, table: str = TABLE, client=None) -> pd.DataFrame:
    """Jumlah stasiun aktif per negara bagian dan bahan bakar, dihitung di BigQuery."""
    if not re.fullmatch(r"[\w-]+\.\w+\.\w+", table):
        raise SpkluError("Nama tabel BigQuery harus berbentuk proyek.dataset.tabel.")
    try:
        if client is None:
            # Diimpor di sini karena paketnya besar dan jarang dibutuhkan.
            from google.cloud import bigquery
            from google.oauth2 import service_account

            credentials = service_account.Credentials.from_service_account_info(dict(account))
            client = bigquery.Client(credentials=credentials, project=credentials.project_id)
        rows = client.query(QUERY.format(table=table)).result(timeout=30)
        return pd.DataFrame([dict(row) for row in rows], columns=["state", "fuel_type", "stations"])
    except Exception as error:
        raise SpkluError(f"BigQuery tidak menjawab: {type(error).__name__}.") from error
