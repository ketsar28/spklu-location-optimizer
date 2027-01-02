"""Pemeriksaan isi yang dikirim komponen peramban.

Siapa pun bisa mengirim isi buatan sendiri lewat sambungan aplikasi tanpa memakai tampilannya,
jadi bentuknya tidak boleh dipercaya begitu saja. Isi yang bentuknya salah diabaikan.
"""


def read_point(value: object) -> tuple[float, float] | None:
    """Titik yang diklik di peta sebagai (lintang, bujur)."""
    if not isinstance(value, dict):
        return None
    spot = value.get("latitude"), value.get("longitude")
    if any(isinstance(part, bool) or not isinstance(part, int | float) for part in spot):
        return None
    latitude, longitude = spot
    if not (abs(latitude) <= 90 and abs(longitude) <= 540):
        return None
    return float(latitude), float(longitude)


def read_file(value: object) -> tuple[str, str] | None:
    """Berkas yang diunggah atau ditempel sebagai (nama, isi)."""
    if not isinstance(value, dict):
        return None
    name, text = value.get("name"), value.get("text")
    if not isinstance(name, str) or not isinstance(text, str):
        return None
    return name[:100], text
