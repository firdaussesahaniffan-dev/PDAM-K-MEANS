"""
services/preprocessing.py
--------------------------
Berisi fungsi-fungsi untuk:
1. Membaca & memvalidasi file upload (CSV/Excel) berisi data mentah pelanggan
2. Menyimpan data mentah ke tabel raw_data
3. Melakukan normalisasi Min-Max terhadap fitur numerik
4. Menyimpan hasil normalisasi ke tabel normalized_data
"""

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from models.db import get_connection

# Kolom wajib yang harus ada di file upload (nama kolom di file boleh
# variasi huruf besar/kecil & spasi, akan dinormalisasi otomatis)
REQUIRED_COLUMNS = [
    "nosamb",
    "nama",
    "avg_pakai",
    "avg_tagihan",
    "total_tagihan",
    "jumlah_periode",
]

FEATURE_COLUMNS = ["avg_pakai", "avg_tagihan", "total_tagihan", "jumlah_periode"]

# Pelanggan yang ditetapkan sebagai outlier ekstrem sesuai penelitian TA
# (lihat sheet VALIDASI_K pada Excel acuan: "N=1674 pelanggan, 1 outlier
# ekstrem 'Asrama Brimob Polda Kaltim' telah dikeluarkan dari analisis").
# Baris ini TETAP disimpan & ditampilkan di halaman Data Pelanggan/Normalisasi
# (persis seperti sheet DATA_CLUSTER & NORMALISASI di Excel yang masih
# mencantumkannya), tapi DIKECUALIKAN dari perhitungan Validasi K,
# Proses K-Means, dan Hasil Cluster -- supaya SSE/Silhouette/DBI/hasil
# cluster akhir aplikasi sama dengan Excel.
OUTLIER_NOSAMB = {"4503728"}

# Alias nama kolom yang sering muncul di file sumber (mis. sheet DATA_CLUSTER
# skripsi memakai "Average_Pakai"/"Average_Tagihan", bukan "Avg_Pakai"/"Avg_Tagihan").
# Key = variasi nama (huruf kecil, spasi sudah jadi underscore), Value = nama baku
# yang dipakai secara internal oleh aplikasi (harus salah satu dari REQUIRED_COLUMNS).
COLUMN_ALIASES = {
    "average_pakai": "avg_pakai",
    "average_tagihan": "avg_tagihan",
    "rata_rata_pakai": "avg_pakai",
    "rata_rata_tagihan": "avg_tagihan",
    "no_samb": "nosamb",
    "nomor_sambungan": "nosamb",
    "nama_pelanggan": "nama",
    "totaltagihan": "total_tagihan",
    "jumlahperiode": "jumlah_periode",
    "jumlah_bulan": "jumlah_periode",
}


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Menyeragamkan nama kolom: lowercase, spasi -> underscore, strip,
    lalu memetakan alias umum (mis. 'average_pakai' -> 'avg_pakai') ke nama
    baku yang dipakai internal aplikasi."""
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    df.columns = [COLUMN_ALIASES.get(c, c) for c in df.columns]
    return df


def read_uploaded_file(filepath: str) -> pd.DataFrame:
    """Membaca file .csv, .xlsx, atau .xls menjadi DataFrame pandas."""
    if filepath.lower().endswith(".csv"):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)
    return _normalize_column_names(df)


def validate_columns(df: pd.DataFrame):
    """
    Memastikan semua kolom wajib ada di DataFrame.
    Mengembalikan (is_valid, missing_columns).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return (len(missing) == 0, missing)


def save_raw_data(df: pd.DataFrame) -> int:
    """
    Menyimpan DataFrame data mentah ke tabel raw_data.
    Baris dengan nilai kosong (NaN) pada kolom fitur numerik akan dibuang,
    karena K-Means tidak bisa memproses missing value.
    Mengembalikan jumlah baris yang berhasil disimpan.
    """
    df = df.copy()

    # Pastikan tipe data numerik benar (kalau ada string seperti "1.234", ubah jadi float)
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=FEATURE_COLUMNS)
    dropped = before - len(df)

    conn = get_connection()
    cur = conn.cursor()
    has_alamat = "alamat" in df.columns
    has_gol = "gol" in df.columns
    has_nama_golongan = "nama_golongan" in df.columns
    for _, row in df.iterrows():
        cur.execute(
            """INSERT INTO raw_data
               (nosamb, nama, alamat, gol, nama_golongan, avg_pakai, avg_tagihan, total_tagihan, jumlah_periode)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                str(row.get("nosamb", "")),
                str(row.get("nama", "")),
                str(row.get("alamat", "")) if has_alamat and pd.notna(row.get("alamat")) else None,
                str(row.get("gol", "")) if has_gol and pd.notna(row.get("gol")) else None,
                str(row.get("nama_golongan", "")) if has_nama_golongan and pd.notna(row.get("nama_golongan")) else None,
                float(row["avg_pakai"]),
                float(row["avg_tagihan"]),
                float(row["total_tagihan"]),
                float(row["jumlah_periode"]),
            ),
        )
    conn.commit()
    conn.close()
    flag_known_outliers()
    _save_cleaning_stats(n_uploaded_total=before, n_dropped_missing=dropped)
    return len(df), dropped


def _save_cleaning_stats(n_uploaded_total: int, n_dropped_missing: int):
    """Menyimpan ringkasan hasil cleaning upload terakhir ke analysis_meta,
    supaya bisa ditampilkan di halaman Cleaning walau user sudah pindah
    halaman / reload browser (bukan cuma flash message sesaat)."""
    import datetime
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO analysis_meta (id) VALUES (1)")
    cur.execute(
        """UPDATE analysis_meta
           SET n_uploaded_total = ?, n_dropped_missing = ?, upload_at = ?
           WHERE id = 1""",
        (n_uploaded_total, n_dropped_missing, datetime.datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


def flag_known_outliers():
    """
    Menandai baris di raw_data yang termasuk daftar OUTLIER_NOSAMB dengan
    is_outlier = 1. Dipanggil otomatis setiap habis upload data baru.
    Tidak menghapus baris (supaya jumlah baris di Data Pelanggan tetap
    sama dengan sheet DATA_CLUSTER Excel), hanya menandainya supaya bisa
    dikecualikan saat Validasi K & Proses K-Means (lihat services/clustering.py).
    """
    if not OUTLIER_NOSAMB:
        return 0
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE raw_data SET is_outlier = 0")
    placeholders = ",".join("?" for _ in OUTLIER_NOSAMB)
    cur.execute(
        f"UPDATE raw_data SET is_outlier = 1 WHERE nosamb IN ({placeholders})",
        tuple(OUTLIER_NOSAMB),
    )
    n_flagged = cur.rowcount
    conn.commit()
    conn.close()
    return n_flagged


def run_normalization():
    """
    Mengambil seluruh data dari raw_data, melakukan normalisasi Min-Max
    dengan sklearn.preprocessing.MinMaxScaler pada 4 fitur numerik,
    lalu menyimpan hasilnya ke tabel normalized_data.

    Rumus Min-Max yang dipakai MinMaxScaler secara internal:
        x_norm = (x - min(x)) / (max(x) - min(x))

    Mengembalikan DataFrame hasil normalisasi (untuk ditampilkan di halaman).
    """
    conn = get_connection()
    raw_df = pd.read_sql_query("SELECT * FROM raw_data", conn)

    if raw_df.empty:
        conn.close()
        return pd.DataFrame()

    scaler = MinMaxScaler()
    normalized_values = scaler.fit_transform(raw_df[FEATURE_COLUMNS])

    norm_df = pd.DataFrame(
        normalized_values,
        columns=["norm_pakai", "norm_tagihan", "norm_total", "norm_periode"],
    )
    norm_df["raw_data_id"] = raw_df["id"].values

    # Kosongkan tabel normalized_data sebelum insert ulang (idempotent)
    cur = conn.cursor()
    cur.execute("DELETE FROM normalized_data")
    for _, row in norm_df.iterrows():
        cur.execute(
            """INSERT INTO normalized_data
               (raw_data_id, norm_pakai, norm_tagihan, norm_total, norm_periode)
               VALUES (?, ?, ?, ?, ?)""",
            (
                int(row["raw_data_id"]),
                float(row["norm_pakai"]),
                float(row["norm_tagihan"]),
                float(row["norm_total"]),
                float(row["norm_periode"]),
            ),
        )
    conn.commit()

    # Gabungkan dengan data raw agar mudah ditampilkan di tabel (nosamb, nama, dst)
    result = raw_df[["id", "nosamb", "nama"] + FEATURE_COLUMNS].copy()
    result = result.merge(
        norm_df, left_on="id", right_on="raw_data_id", suffixes=("", "_n")
    )
    conn.close()
    return result
