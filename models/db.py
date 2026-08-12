"""
models/db.py
------------
Modul ini bertanggung jawab untuk:
1. Membuat koneksi ke database SQLite
2. Membuat skema tabel (jika belum ada)
3. Menyediakan fungsi-fungsi helper CRUD sederhana yang dipakai oleh app.py

Skema tabel mengikuti spesifikasi Tugas Akhir:
- raw_data          : data mentah pelanggan (hasil upload)
- normalized_data   : hasil normalisasi Min-Max dari raw_data
- validation_metrics: hasil SSE & Silhouette Score untuk tiap k (Elbow Method)
- cluster_results   : hasil label cluster akhir untuk tiap baris data
- cluster_centroids : titik pusat (centroid) tiap cluster hasil KMeans final
- app_users         : data pengguna aplikasi (untuk menu "Manajemen User")
"""

import sqlite3
import os

# Lokasi file database (satu folder di atas models/, yaitu data/pdam.db)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "pdam.db")


def get_connection():
    """Membuka koneksi baru ke SQLite dan mengaktifkan foreign key + row factory (agar hasil query bisa diakses seperti dict)."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Membuat semua tabel jika belum ada. Dipanggil sekali saat aplikasi start."""
    conn = get_connection()
    cur = conn.cursor()

    # 1. Tabel data mentah hasil upload (belum dinormalisasi, belum ada cluster)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS raw_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nosamb TEXT,
            nama TEXT,
            alamat TEXT,
            gol TEXT,
            nama_golongan TEXT,
            avg_pakai REAL NOT NULL,
            avg_tagihan REAL NOT NULL,
            total_tagihan REAL NOT NULL,
            jumlah_periode REAL NOT NULL,
            is_outlier INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Migrasi ringan untuk DB lama yang belum punya kolom is_outlier/alamat/gol/nama_golongan
    # (dipakai untuk menandai pelanggan ekstrem yang dikeluarkan dari
    # perhitungan K-Means, PERSIS seperti catatan di sheet VALIDASI_K
    # pada Excel acuan: N=1674, bukan 1675, karena 1 outlier ekstrem
    # "Asrama Brimob Polda Kaltim" dikeluarkan dari analisis; dan kolom
    # Gol/Nama Golongan/Alamat dipakai halaman Data Pelanggan, Analisis
    # Golongan, Karakteristik Cluster -- sesuai sheet DATA_CLUSTER Excel).
    raw_cols = {row[1] for row in cur.execute("PRAGMA table_info(raw_data)")}
    if "is_outlier" not in raw_cols:
        cur.execute("ALTER TABLE raw_data ADD COLUMN is_outlier INTEGER NOT NULL DEFAULT 0")
    if "alamat" not in raw_cols:
        cur.execute("ALTER TABLE raw_data ADD COLUMN alamat TEXT")
    if "gol" not in raw_cols:
        cur.execute("ALTER TABLE raw_data ADD COLUMN gol TEXT")
    if "nama_golongan" not in raw_cols:
        cur.execute("ALTER TABLE raw_data ADD COLUMN nama_golongan TEXT")

    # 2. Tabel hasil normalisasi Min-Max, mereferensi raw_data
    cur.execute("""
        CREATE TABLE IF NOT EXISTS normalized_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_data_id INTEGER NOT NULL,
            norm_pakai REAL NOT NULL,
            norm_tagihan REAL NOT NULL,
            norm_total REAL NOT NULL,
            norm_periode REAL NOT NULL,
            FOREIGN KEY (raw_data_id) REFERENCES raw_data (id) ON DELETE CASCADE
        )
    """)

    # 3. Tabel metrik validasi jumlah cluster (Elbow Method + Silhouette Score
    #    + Davies-Bouldin Index + Calinski-Harabasz Index)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS validation_metrics (
            k INTEGER PRIMARY KEY,
            sse REAL NOT NULL,
            silhouette_score REAL,
            davies_bouldin REAL,
            calinski_harabasz REAL
        )
    """)
    # Migrasi ringan: kalau DB lama sudah ada tapi belum punya kolom baru,
    # tambahkan kolomnya supaya tidak error "no such column".
    existing_cols = {row[1] for row in cur.execute("PRAGMA table_info(validation_metrics)")}
    if "davies_bouldin" not in existing_cols:
        cur.execute("ALTER TABLE validation_metrics ADD COLUMN davies_bouldin REAL")
    if "calinski_harabasz" not in existing_cols:
        cur.execute("ALTER TABLE validation_metrics ADD COLUMN calinski_harabasz REAL")

    # 4. Tabel hasil clustering final, mereferensi normalized_data
    cur.execute("""
        CREATE TABLE IF NOT EXISTS cluster_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            normalized_data_id INTEGER NOT NULL,
            cluster_label INTEGER NOT NULL,
            centroid_id INTEGER NOT NULL,
            FOREIGN KEY (normalized_data_id) REFERENCES normalized_data (id) ON DELETE CASCADE
        )
    """)

    # 5. Tabel centroid akhir tiap cluster (dalam skala ternormalisasi + skala asli)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS cluster_centroids (
            cluster_label INTEGER PRIMARY KEY,
            centroid_pakai REAL NOT NULL,
            centroid_tagihan REAL NOT NULL,
            centroid_total REAL NOT NULL,
            centroid_periode REAL NOT NULL,
            centroid_pakai_asli REAL,
            centroid_tagihan_asli REAL,
            centroid_total_asli REAL,
            centroid_periode_asli REAL,
            insight_label TEXT
        )
    """)
    cc_cols = {row[1] for row in cur.execute("PRAGMA table_info(cluster_centroids)")}
    for col in ["centroid_pakai_asli", "centroid_tagihan_asli", "centroid_total_asli", "centroid_periode_asli"]:
        if col not in cc_cols:
            cur.execute(f"ALTER TABLE cluster_centroids ADD COLUMN {col} REAL")

    # 6. Tabel meta info run terakhir (k terpilih, tanggal analisis, dsb) -> dipakai Dashboard
    cur.execute("""
        CREATE TABLE IF NOT EXISTS analysis_meta (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            k_final INTEGER,
            silhouette_final REAL,
            feature_x TEXT DEFAULT 'avg_pakai',
            feature_y TEXT DEFAULT 'avg_tagihan',
            n_uploaded_total INTEGER,
            n_dropped_missing INTEGER,
            upload_at TIMESTAMP,
            last_run_at TIMESTAMP
        )
    """)
    am_cols = {row[1] for row in cur.execute("PRAGMA table_info(analysis_meta)")}
    for col, coltype in [("n_uploaded_total", "INTEGER"), ("n_dropped_missing", "INTEGER"), ("upload_at", "TIMESTAMP")]:
        if col not in am_cols:
            cur.execute(f"ALTER TABLE analysis_meta ADD COLUMN {col} {coltype}")

    # 7. Tabel sederhana untuk menu "Manajemen User"
    cur.execute("""
        CREATE TABLE IF NOT EXISTS app_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            nama_lengkap TEXT,
            role TEXT DEFAULT 'Operator',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Seed satu user admin default supaya tabel tidak kosong
    cur.execute("SELECT COUNT(*) FROM app_users")
    if cur.fetchone()[0] == 0:
        cur.execute(
            "INSERT INTO app_users (username, nama_lengkap, role) VALUES (?, ?, ?)",
            ("admin", "Administrator PDAM", "Admin"),
        )

    conn.commit()
    conn.close()


def reset_analysis_data():
    """
    Menghapus seluruh data hasil analisis lama (raw_data, normalized_data,
    validation_metrics, cluster_results, cluster_centroids, analysis_meta).
    Dipanggil setiap kali ada upload dataset baru, karena workflow aplikasi
    ini didesain untuk satu dataset aktif pada satu waktu (sesuai alur skripsi:
    upload -> preprocessing -> validasi k -> clustering -> hasil).
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM cluster_results")
    cur.execute("DELETE FROM cluster_centroids")
    cur.execute("DELETE FROM validation_metrics")
    cur.execute("DELETE FROM normalized_data")
    cur.execute("DELETE FROM raw_data")
    cur.execute("DELETE FROM analysis_meta")
    conn.commit()
    conn.close()
