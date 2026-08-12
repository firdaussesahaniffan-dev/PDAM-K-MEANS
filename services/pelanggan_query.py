"""
services/pelanggan_query.py
-----------------------------
Modul BARU (Tahap 2) untuk kebutuhan tabel "Detail Pelanggan per Cluster".

PENTING: modul ini HANYA melakukan SELECT/JOIN read-only terhadap hasil
clustering yang SUDAH tersimpan di database (cluster_results, raw_data,
cluster_centroids). Modul ini TIDAK menjalankan K-Means, TIDAK mengubah
normalisasi, TIDAK mengubah centroid, dan TIDAK mengubah hasil cluster
yang sudah ada -- murni untuk keperluan menampilkan, memfilter, mencari,
mengurutkan, dan mempaginasi data pelanggan yang sudah dianalisis.

Dipakai oleh:
- Halaman Hasil Cluster (Fitur 1 & 2: tabel pelanggan per cluster + filter)
- Halaman Rekomendasi (Fitur 7: tabel rekomendasi per pelanggan)
- Export Excel/PDF (Fitur 8: export sesuai filter aktif)
"""

import pandas as pd
from models.db import get_connection

# Whitelist kolom yang boleh dipakai untuk ORDER BY, supaya nilai dari
# query string TIDAK PERNAH disisipkan mentah-mentah ke SQL (mencegah SQL
# injection lewat parameter ?sort=).
SORTABLE_COLUMNS = {
    "nosamb": "rd.nosamb",
    "nama": "rd.nama",
    "alamat": "rd.alamat",
    "gol": "rd.gol",
    "nama_golongan": "rd.nama_golongan",
    "avg_pakai": "rd.avg_pakai",
    "avg_tagihan": "rd.avg_tagihan",
    "total_tagihan": "rd.total_tagihan",
    "jumlah_periode": "rd.jumlah_periode",
    "cluster_label": "cr.cluster_label",
}

BASE_SELECT = """
    SELECT rd.nosamb, rd.nama, rd.alamat, rd.gol, rd.nama_golongan,
           rd.avg_pakai, rd.avg_tagihan, rd.total_tagihan, rd.jumlah_periode,
           cr.cluster_label, cc.insight_label
    FROM cluster_results cr
    JOIN normalized_data nd ON cr.normalized_data_id = nd.id
    JOIN raw_data rd ON nd.raw_data_id = rd.id
    LEFT JOIN cluster_centroids cc ON cc.cluster_label = cr.cluster_label
"""

BASE_COUNT = """
    SELECT COUNT(*)
    FROM cluster_results cr
    JOIN normalized_data nd ON cr.normalized_data_id = nd.id
    JOIN raw_data rd ON nd.raw_data_id = rd.id
"""


def _build_where(filters: dict):
    """Membangun klausa WHERE + parameter secara parameterized (aman dari SQL injection)."""
    filters = filters or {}
    clauses = []
    params = []

    if filters.get("cluster") not in (None, "", "all"):
        try:
            clauses.append("cr.cluster_label = ?")
            params.append(int(filters["cluster"]))
        except (TypeError, ValueError):
            pass

    if filters.get("gol") not in (None, "", "all"):
        clauses.append("rd.gol = ?")
        params.append(filters["gol"])

    if filters.get("nama_golongan") not in (None, "", "all"):
        clauses.append("rd.nama_golongan = ?")
        params.append(filters["nama_golongan"])

    if filters.get("nama"):
        clauses.append("rd.nama LIKE ?")
        params.append(f"%{filters['nama']}%")

    if filters.get("nosamb"):
        clauses.append("rd.nosamb LIKE ?")
        params.append(f"%{filters['nosamb']}%")

    q = filters.get("q")
    if q:
        like = f"%{q}%"
        clauses.append("(rd.nama LIKE ? OR rd.nosamb LIKE ? OR rd.alamat LIKE ?)")
        params.extend([like, like, like])

    where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def get_filter_options():
    """Mengembalikan pilihan dropdown untuk filter: daftar cluster, Gol, dan Nama Golongan
    yang benar-benar muncul pada data yang sudah di-cluster."""
    conn = get_connection()
    clusters = [row[0] for row in conn.execute(
        "SELECT DISTINCT cluster_label FROM cluster_results ORDER BY cluster_label"
    ).fetchall()]
    gols = [row[0] for row in conn.execute(
        """SELECT DISTINCT rd.gol FROM raw_data rd
           JOIN normalized_data nd ON nd.raw_data_id = rd.id
           JOIN cluster_results cr ON cr.normalized_data_id = nd.id
           WHERE rd.gol IS NOT NULL AND TRIM(rd.gol) != ''
           ORDER BY rd.gol"""
    ).fetchall()]
    golongans = [row[0] for row in conn.execute(
        """SELECT DISTINCT rd.nama_golongan FROM raw_data rd
           JOIN normalized_data nd ON nd.raw_data_id = rd.id
           JOIN cluster_results cr ON cr.normalized_data_id = nd.id
           WHERE rd.nama_golongan IS NOT NULL AND TRIM(rd.nama_golongan) != ''
           ORDER BY rd.nama_golongan"""
    ).fetchall()]
    conn.close()
    return {"clusters": clusters, "gols": gols, "golongans": golongans}


def query_pelanggan(filters=None, sort="cluster_label", direction="asc", page=1, per_page=20):
    """Query pelanggan hasil cluster dengan filter + sort + pagination (untuk tampilan tabel)."""
    where_sql, params = _build_where(filters)
    sort_col = SORTABLE_COLUMNS.get(sort, "cr.cluster_label")
    direction = "DESC" if str(direction).lower() == "desc" else "ASC"
    page = max(int(page or 1), 1)

    conn = get_connection()
    total = conn.execute(BASE_COUNT + where_sql, params).fetchone()[0]

    offset = (page - 1) * per_page
    full_query = (
        BASE_SELECT + where_sql +
        f" ORDER BY {sort_col} {direction}, rd.nama ASC LIMIT ? OFFSET ?"
    )
    rows = conn.execute(full_query, params + [per_page, offset]).fetchall()
    conn.close()

    return {
        "rows": [dict(r) for r in rows],
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": max((total + per_page - 1) // per_page, 1),
    }


def query_pelanggan_all(filters=None, sort="cluster_label", direction="asc") -> pd.DataFrame:
    """Query pelanggan hasil cluster dengan filter + sort, TANPA pagination.
    Dipakai khusus untuk export (Fitur 8) supaya export mengikuti filter aktif."""
    where_sql, params = _build_where(filters)
    sort_col = SORTABLE_COLUMNS.get(sort, "cr.cluster_label")
    direction = "DESC" if str(direction).lower() == "desc" else "ASC"

    conn = get_connection()
    full_query = BASE_SELECT + where_sql + f" ORDER BY {sort_col} {direction}, rd.nama ASC"
    df = pd.read_sql_query(full_query, conn, params=params)
    conn.close()
    return df


def has_active_filters(filters: dict) -> bool:
    if not filters:
        return False
    return any(v not in (None, "", "all") for v in filters.values())
