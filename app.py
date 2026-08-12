"""
app.py
------
Aplikasi web Segmentasi Pelanggan PDAM menggunakan K-Means Clustering.
Alur: Upload data mentah -> Preprocessing (normalisasi) -> Validasi k
      (Elbow + Silhouette) -> Clustering final -> Visualisasi & Insight -> Export.
"""

import os
import pandas as pd
from flask import (
    Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
)

from models.db import init_db, get_connection, reset_analysis_data
from services import preprocessing, clustering, export as export_service, golongan as golongan_service
from services import pelanggan_query

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "pdam-kmeans-skripsi-secret-key"  # dipakai untuk flash message


@app.template_filter("clabel")
def cluster_label_display(value):
    """Tampilan nomor cluster mulai dari 1 (cluster_label=0 di database -> tampil
    "Cluster 1", dst). HANYA mengubah teks yang ditampilkan ke pengguna --
    nilai cluster_label asli di database, parameter filter/URL (?cluster=0),
    dan seluruh perhitungan K-Means TIDAK berubah sama sekali."""
    try:
        return int(value) + 1
    except (TypeError, ValueError):
        return value

ALLOWED_EXT = {"csv", "xlsx", "xls"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ---------------------------------------------------------------------------
# Inisialisasi database saat aplikasi start
# ---------------------------------------------------------------------------
init_db()

# Tandai ulang outlier yang sudah diketahui (lihat preprocessing.OUTLIER_NOSAMB)
# setiap kali app start, supaya database yang sudah pernah diisi SEBELUM fix ini
# ditambahkan juga otomatis diperbaiki tanpa perlu upload ulang data.
preprocessing.flag_known_outliers()


# ---------------------------------------------------------------------------
# Helper: cek status pipeline (dipakai banyak halaman untuk tahu "sudah sampai
# tahap mana" prosesnya, dan untuk menonaktifkan menu yang belum bisa diakses)
# ---------------------------------------------------------------------------
def get_pipeline_status():
    conn = get_connection()
    n_raw = conn.execute("SELECT COUNT(*) FROM raw_data").fetchone()[0]
    n_norm = conn.execute("SELECT COUNT(*) FROM normalized_data").fetchone()[0]
    n_val = conn.execute("SELECT COUNT(*) FROM validation_metrics").fetchone()[0]
    n_cluster = conn.execute("SELECT COUNT(*) FROM cluster_results").fetchone()[0]
    meta = conn.execute("SELECT * FROM analysis_meta WHERE id = 1").fetchone()
    conn.close()
    return {
        "has_raw": n_raw > 0,
        "has_norm": n_norm > 0,
        "has_validation": n_val > 0,
        "has_cluster": n_cluster > 0,
        "n_raw": n_raw,
        "meta": dict(meta) if meta else None,
    }


@app.context_processor
def inject_status():
    """Membuat status pipeline tersedia otomatis di semua template (untuk sidebar)."""
    return {"pipeline_status": get_pipeline_status()}


# ---------------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------------
@app.route("/")
@app.route("/dashboard")
def dashboard():
    conn = get_connection()

    n_pelanggan_unik = conn.execute("SELECT COUNT(DISTINCT nosamb) FROM raw_data").fetchone()[0]
    n_record = conn.execute("SELECT COUNT(*) FROM raw_data").fetchone()[0]
    n_clustered = conn.execute("SELECT COUNT(*) FROM cluster_results").fetchone()[0]
    total_tagihan = conn.execute("SELECT COALESCE(SUM(total_tagihan),0) FROM raw_data").fetchone()[0]
    meta_row = conn.execute("SELECT * FROM analysis_meta WHERE id = 1").fetchone()
    meta = dict(meta_row) if meta_row else None

    conn.close()

    cluster_summary = clustering.get_cluster_summary()
    cluster_chart_data = {
        "labels": [],
        "values": [],
    }
    if not cluster_summary.empty:
        cluster_chart_data["labels"] = [
            f"{row['insight_label']} ({row['persentase']}%)" for _, row in cluster_summary.iterrows()
        ]
        cluster_chart_data["counts"] = cluster_summary["jumlah_pelanggan"].tolist()

    return render_template(
        "dashboard.html",
        n_pelanggan_unik=n_pelanggan_unik,
        n_record=n_record,
        n_clustered=n_clustered,
        total_tagihan=total_tagihan,
        meta=meta,
        cluster_chart_data=cluster_chart_data,
        cluster_summary=cluster_summary.to_dict("records") if not cluster_summary.empty else [],
    )


# ---------------------------------------------------------------------------
# DATA PELANGGAN (lihat isi raw_data, dengan pencarian & pagination sederhana)
# ---------------------------------------------------------------------------
@app.route("/data-pelanggan")
def data_pelanggan():
    q = request.args.get("q", "").strip()
    page = max(int(request.args.get("page", 1)), 1)
    per_page = 25

    conn = get_connection()
    if q:
        like = f"%{q}%"
        total = conn.execute(
            "SELECT COUNT(*) FROM raw_data WHERE nama LIKE ? OR nosamb LIKE ?", (like, like)
        ).fetchone()[0]
        rows = conn.execute(
            """SELECT * FROM raw_data WHERE nama LIKE ? OR nosamb LIKE ?
               ORDER BY id LIMIT ? OFFSET ?""",
            (like, like, per_page, (page - 1) * per_page),
        ).fetchall()
    else:
        total = conn.execute("SELECT COUNT(*) FROM raw_data").fetchone()[0]
        rows = conn.execute(
            "SELECT * FROM raw_data ORDER BY id LIMIT ? OFFSET ?",
            (per_page, (page - 1) * per_page),
        ).fetchall()
    conn.close()

    total_pages = max((total + per_page - 1) // per_page, 1)

    return render_template(
        "data_pelanggan.html",
        rows=rows,
        q=q,
        page=page,
        total_pages=total_pages,
        total=total,
    )


# ---------------------------------------------------------------------------
# UPLOAD DATA (tahap 1)
# ---------------------------------------------------------------------------
@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("Silakan pilih file terlebih dahulu.", "danger")
            return redirect(url_for("upload"))

        if not allowed_file(file.filename):
            flash("Format file tidak didukung. Gunakan .csv, .xlsx, atau .xls.", "danger")
            return redirect(url_for("upload"))

        filepath = os.path.join(UPLOAD_DIR, file.filename)
        file.save(filepath)

        try:
            df = preprocessing.read_uploaded_file(filepath)
        except Exception as e:
            flash(f"Gagal membaca file: {e}", "danger")
            return redirect(url_for("upload"))

        is_valid, missing = preprocessing.validate_columns(df)
        if not is_valid:
            flash(
                f"Kolom wajib tidak lengkap. Kolom hilang: {', '.join(missing)}. "
                f"Kolom wajib: {', '.join(preprocessing.REQUIRED_COLUMNS)}.",
                "danger",
            )
            return redirect(url_for("upload"))

        # Reset seluruh hasil analisis lama karena dataset aktif diganti
        reset_analysis_data()
        n_saved, n_dropped = preprocessing.save_raw_data(df)

        msg = f"Berhasil mengunggah {n_saved} baris data mentah ke database."
        if n_dropped:
            msg += f" ({n_dropped} baris dilewati karena data tidak lengkap/kosong.)"
        flash(msg, "success")
        return redirect(url_for("normalisasi"))

    return render_template("upload.html")


@app.route("/upload/sample")
def download_sample():
    """Menyediakan file contoh CSV data mentah agar user bisa langsung mencoba aplikasi."""
    import numpy as np
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame({
        "Nosamb": [f"SB{1000+i}" for i in range(n)],
        "Nama": [f"Pelanggan {i+1}" for i in range(n)],
        "Avg_Pakai": rng.integers(5, 60, n),
        "Avg_Tagihan": rng.integers(20000, 400000, n),
        "Total_Tagihan": rng.integers(200000, 4000000, n),
        "Jumlah_Periode": rng.integers(6, 12, n),
    })
    sample_path = os.path.join(UPLOAD_DIR, "contoh_data_mentah.csv")
    df.to_csv(sample_path, index=False)
    return send_file(sample_path, as_attachment=True, download_name="contoh_data_mentah.csv")


# ---------------------------------------------------------------------------
# NORMALISASI (tahap 2)
# ---------------------------------------------------------------------------
@app.route("/normalisasi", methods=["GET", "POST"])
def normalisasi():
    status = get_pipeline_status()
    if not status["has_raw"]:
        flash("Belum ada data mentah. Silakan upload data terlebih dahulu.", "warning")
        return redirect(url_for("upload"))

    if request.method == "POST":
        preprocessing.run_normalization()
        flash("Normalisasi Min-Max berhasil dijalankan.", "success")
        return redirect(url_for("normalisasi"))

    conn = get_connection()
    has_norm = conn.execute("SELECT COUNT(*) FROM normalized_data").fetchone()[0] > 0
    conn.close()

    preview = pd.DataFrame()
    if has_norm:
        conn = get_connection()
        preview = pd.read_sql_query(
            """SELECT rd.nosamb, rd.nama, rd.avg_pakai, rd.avg_tagihan, rd.total_tagihan, rd.jumlah_periode,
                      nd.norm_pakai, nd.norm_tagihan, nd.norm_total, nd.norm_periode
               FROM normalized_data nd JOIN raw_data rd ON nd.raw_data_id = rd.id
               ORDER BY nd.id LIMIT 100""",
            conn,
        )
        conn.close()

    return render_template(
        "normalisasi.html",
        has_norm=has_norm,
        preview=preview.to_dict("records"),
        n_raw=status["n_raw"],
    )


# ---------------------------------------------------------------------------
# VALIDASI K (tahap 3) - Elbow Method & Silhouette Score
# ---------------------------------------------------------------------------
@app.route("/validasi-k", methods=["GET", "POST"])
def validasi_k():
    status = get_pipeline_status()
    if not status["has_norm"]:
        flash("Jalankan normalisasi data terlebih dahulu.", "warning")
        return redirect(url_for("normalisasi"))

    if request.method == "POST":
        clustering.validate_k(1, 10)
        flash("Validasi jumlah cluster (k=1..10) berhasil dijalankan.", "success")
        return redirect(url_for("validasi_k"))

    conn = get_connection()
    metrics = conn.execute("SELECT * FROM validation_metrics ORDER BY k").fetchall()
    conn.close()

    metrics_list = [dict(m) for m in metrics]

    # Normalisasi key 'silhouette'/'dbi'/'ch' supaya konsisten dipakai oleh
    # clustering.recommend_k() (yang memakai key pendek, bukan nama kolom DB)
    metrics_for_reco = [
        {
            "k": m["k"], "sse": m["sse"],
            "silhouette": m["silhouette_score"],
            "dbi": m["davies_bouldin"],
            "ch": m["calinski_harabasz"],
        }
        for m in metrics_list
    ]
    recommendation = clustering.recommend_k(metrics_for_reco) if metrics_for_reco else None

    # Siapkan interpretasi per baris untuk ditampilkan di tabel
    ch_values = [m["ch"] for m in metrics_for_reco]
    interpreted = []
    for m in metrics_for_reco:
        sil_label, sil_desc = clustering.interpret_silhouette(m["silhouette"])
        dbi_label, dbi_desc = clustering.interpret_dbi(m["dbi"])
        ch_label, ch_desc = clustering.interpret_ch(m["ch"], ch_values)
        interpreted.append({
            **m,
            "sil_label": sil_label, "dbi_label": dbi_label, "ch_label": ch_label,
        })

    return render_template(
        "validasi_k.html",
        metrics=metrics_list,
        metrics_interpreted=interpreted,
        recommendation=recommendation,
    )


# ---------------------------------------------------------------------------
# CLUSTERING FINAL + HASIL (tahap 4 & 5 & 6)
# ---------------------------------------------------------------------------
@app.route("/clustering", methods=["GET", "POST"])
def clustering_final():
    status = get_pipeline_status()
    if not status["has_validation"]:
        flash("Jalankan validasi jumlah cluster (k) terlebih dahulu.", "warning")
        return redirect(url_for("validasi_k"))

    if request.method == "POST":
        k = int(request.form.get("k", 3))
        # Validasi feature_x/feature_y terhadap whitelist kolom yang sah,
        # supaya nilai dari form TIDAK PERNAH disisipkan mentah-mentah ke
        # query SQL (mencegah SQL injection lewat parameter ini).
        feature_x = request.form.get("feature_x", "avg_pakai")
        feature_y = request.form.get("feature_y", "avg_tagihan")
        if feature_x not in preprocessing.FEATURE_COLUMNS:
            feature_x = "avg_pakai"
        if feature_y not in preprocessing.FEATURE_COLUMNS:
            feature_y = "avg_tagihan"
        clustering.run_final_clustering(k, feature_x, feature_y)
        flash(f"Clustering final dengan k={k} berhasil dijalankan.", "success")
        return redirect(url_for("hasil_cluster"))

    return redirect(url_for("hasil_cluster"))


@app.route("/hasil-cluster")
def hasil_cluster():
    status = get_pipeline_status()

    conn = get_connection()
    meta_row = conn.execute("SELECT * FROM analysis_meta WHERE id = 1").fetchone()
    meta = dict(meta_row) if meta_row else None
    conn.close()

    summary = clustering.get_cluster_summary()

    scatter_data = {"labels": [], "series": []}
    feature_x = meta["feature_x"] if meta else "avg_pakai"
    feature_y = meta["feature_y"] if meta else "avg_tagihan"
    # Validasi ulang (defense-in-depth) sebelum dipakai untuk membangun query SQL
    # di bawah, karena feature_x/feature_y ini disisipkan langsung ke f-string SQL.
    if feature_x not in preprocessing.FEATURE_COLUMNS:
        feature_x = "avg_pakai"
    if feature_y not in preprocessing.FEATURE_COLUMNS:
        feature_y = "avg_tagihan"

    if status["has_cluster"]:
        conn = get_connection()
        detail = pd.read_sql_query(
            f"""SELECT cr.cluster_label, rd.{feature_x} as x, rd.{feature_y} as y
                FROM cluster_results cr
                JOIN normalized_data nd ON cr.normalized_data_id = nd.id
                JOIN raw_data rd ON nd.raw_data_id = rd.id""",
            conn,
        )
        conn.close()
        for label in sorted(detail["cluster_label"].unique()):
            sub = detail[detail["cluster_label"] == label]
            scatter_data["series"].append({
                "label": f"Cluster {label + 1}",
                "points": [{"x": r.x, "y": r.y} for r in sub.itertuples()],
            })

    conn = get_connection()
    val_rows = conn.execute("SELECT * FROM validation_metrics ORDER BY k").fetchall()
    conn.close()
    validation_metrics = [dict(v) for v in val_rows]
    best_k_row = max(
        (v for v in validation_metrics if v.get("silhouette_score") is not None),
        key=lambda v: v["silhouette_score"],
        default=None,
    )
    best_k = best_k_row["k"] if best_k_row else None

    metrics_for_reco = [
        {
            "k": m["k"], "sse": m["sse"],
            "silhouette": m["silhouette_score"],
            "dbi": m["davies_bouldin"],
            "ch": m["calinski_harabasz"],
        }
        for m in validation_metrics
    ]
    recommendation = clustering.recommend_k(metrics_for_reco) if metrics_for_reco else None

    sil_label, sil_desc = clustering.interpret_silhouette(meta["silhouette_final"] if meta else None)

    # -----------------------------------------------------------------
    # FITUR 1 & 2 (Tahap 2): tabel detail pelanggan per cluster, dengan
    # filter (Cluster/Gol/Nama Golongan/Nama/No Samb), search, sorting,
    # dan pagination. Read-only terhadap hasil cluster yang sudah ada,
    # TIDAK memengaruhi perhitungan K-Means sama sekali.
    # -----------------------------------------------------------------
    table_filters = {
        "cluster": request.args.get("cluster", "all"),
        "gol": request.args.get("gol", "all"),
        "nama_golongan": request.args.get("nama_golongan", "all"),
        "nama": request.args.get("nama", "").strip(),
        "nosamb": request.args.get("nosamb", "").strip(),
        "q": request.args.get("q", "").strip(),
    }
    table_sort = request.args.get("sort", "cluster_label")
    table_dir = request.args.get("dir", "asc")
    table_page = max(int(request.args.get("page", 1) or 1), 1)

    filter_options = pelanggan_query.get_filter_options() if status["has_cluster"] else {"clusters": [], "gols": [], "golongans": []}
    pelanggan_table = (
        pelanggan_query.query_pelanggan(table_filters, table_sort, table_dir, table_page, per_page=20)
        if status["has_cluster"] else {"rows": [], "total": 0, "total_pages": 1, "page": 1}
    )

    return render_template(
        "hasil_cluster.html",
        has_cluster=status["has_cluster"],
        summary=summary.to_dict("records") if not summary.empty else [],
        meta=meta,
        scatter_data=scatter_data,
        feature_x=feature_x,
        feature_y=feature_y,
        feature_options=preprocessing.FEATURE_COLUMNS,
        validation_metrics=validation_metrics,
        best_k=best_k,
        recommendation=recommendation,
        sil_label=sil_label,
        sil_desc=sil_desc,
        table_filters=table_filters,
        table_sort=table_sort,
        table_dir=table_dir,
        filter_options=filter_options,
        pelanggan_table=pelanggan_table,
    )


# ---------------------------------------------------------------------------
# REKOMENDASI (insight otomatis dalam bentuk narasi + rekomendasi tindakan)
# ---------------------------------------------------------------------------
REKOMENDASI_TEMPLATE = {
    ("Tinggi", "Tinggi"): "Prioritas analisis lebih lanjut terhadap pelanggan dengan konsumsi dan tagihan tinggi. Verifikasi meter dan riwayat tagihan pelanggan bertagihan besar untuk memastikan akurasi pencatatan, serta pertimbangkan program efisiensi/edukasi pemakaian air.",
    ("Rendah", "Rendah"): "Monitoring rutin terhadap pola pemakaian dan status keaktifan pelanggan. Lakukan pengecekan berkala apakah sambungan masih aktif digunakan, terutama untuk pelanggan dengan riwayat periode tercatat pendek.",
    ("Sedang", "Sedang"): "Evaluasi berkala terhadap konsistensi pemakaian dan tagihan. Pantau tren pemakaian per periode untuk mendeteksi potensi kebocoran atau perubahan pola secara dini pada kelompok pelanggan mayoritas ini.",
}


# ---------------------------------------------------------------------------
# EDA (Exploratory Data Analysis) -- statistik deskriptif & distribusi
# ---------------------------------------------------------------------------
@app.route("/eda")
def eda():
    status = get_pipeline_status()
    if not status["has_raw"]:
        flash("Belum ada data mentah. Silakan upload data terlebih dahulu.", "warning")
        return redirect(url_for("upload"))

    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT avg_pakai, avg_tagihan, total_tagihan, jumlah_periode, gol, is_outlier FROM raw_data",
        conn,
    )
    conn.close()

    stats = {}
    for col, label in [
        ("avg_pakai", "Average Pemakaian (m3)"),
        ("avg_tagihan", "Average Tagihan (Rp)"),
        ("total_tagihan", "Total Tagihan (Rp)"),
        ("jumlah_periode", "Jumlah Periode"),
    ]:
        s = df[col]
        stats[col] = {
            "label": label,
            "mean": float(s.mean()),
            "median": float(s.median()),
            "min": float(s.min()),
            "max": float(s.max()),
            "std": float(s.std()),
        }

    # Histogram sederhana (10 bin) untuk Avg_Pakai & Avg_Tagihan, memakai
    # data TANPA outlier supaya bin tidak didominasi 1 titik ekstrem.
    df_clean = df[df["is_outlier"] == 0]
    hist = {}
    for col in ["avg_pakai", "avg_tagihan"]:
        counts, edges = pd.cut(df_clean[col], bins=10, retbins=True)
        vc = counts.value_counts().sort_index()
        hist[col] = {
            "labels": [f"{edges[i]:,.0f}-{edges[i+1]:,.0f}" for i in range(len(edges) - 1)],
            "values": vc.tolist(),
        }

    gol_dist = (
        df["gol"].fillna("Tidak Diketahui").value_counts().to_dict()
        if "gol" in df.columns and df["gol"].notna().any()
        else {}
    )

    return render_template(
        "eda.html",
        has_raw=status["has_raw"],
        stats=stats,
        hist=hist,
        gol_dist=gol_dist,
        n_raw=status["n_raw"],
        n_outlier=int(df["is_outlier"].sum()),
    )


# ---------------------------------------------------------------------------
# ANALISIS GOLONGAN -- distribusi golongan resmi per cluster
# ---------------------------------------------------------------------------
@app.route("/analisis-golongan")
def analisis_golongan():
    status = get_pipeline_status()
    data = golongan_service.get_cluster_golongan_crosstab() if status["has_cluster"] else None
    return render_template(
        "analisis_golongan.html",
        has_cluster=status["has_cluster"],
        data=data,
        referensi=golongan_service.REFERENSI_GOLONGAN,
    )


# ---------------------------------------------------------------------------
# KARAKTERISTIK CLUSTER -- ringkasan & interpretasi tiap cluster
# ---------------------------------------------------------------------------
@app.route("/karakteristik-cluster")
def karakteristik_cluster():
    status = get_pipeline_status()
    summary = clustering.get_cluster_summary() if status["has_cluster"] else pd.DataFrame()
    golongan_data = golongan_service.get_cluster_golongan_crosstab() if status["has_cluster"] else None
    dominan_map = {}
    if golongan_data:
        for row in golongan_data["rows"]:
            dominan_map[row["cluster"]] = row["dominan"]

    rows = []
    for _, row in summary.iterrows():
        label = row["insight_label"] or ""
        peringkat = "Tinggi" if "Tinggi" in label else ("Rendah" if "Rendah" in label else "Sedang")
        row_dict = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()}
        rows.append({
            **row_dict,
            "peringkat": peringkat,
            "dominan_golongan": dominan_map.get(int(row["cluster_label"])),
        })

    return render_template(
        "karakteristik_cluster.html",
        has_cluster=status["has_cluster"],
        rows=rows,
    )


# ---------------------------------------------------------------------------
# DETAIL PELANGGAN -- info lengkap 1 pelanggan
# ---------------------------------------------------------------------------
@app.route("/pelanggan/<nosamb>")
def detail_pelanggan(nosamb):
    conn = get_connection()
    row = conn.execute("SELECT * FROM raw_data WHERE nosamb = ?", (nosamb,)).fetchone()
    if row is None:
        conn.close()
        flash(f"Pelanggan dengan No. Sambungan {nosamb} tidak ditemukan.", "danger")
        return redirect(url_for("data_pelanggan"))

    cluster_row = conn.execute(
        """SELECT cr.cluster_label, cc.insight_label
           FROM raw_data rd
           JOIN normalized_data nd ON nd.raw_data_id = rd.id
           JOIN cluster_results cr ON cr.normalized_data_id = nd.id
           LEFT JOIN cluster_centroids cc ON cc.cluster_label = cr.cluster_label
           WHERE rd.nosamb = ?""",
        (nosamb,),
    ).fetchone()
    conn.close()

    pelanggan = dict(row)
    cluster_info = dict(cluster_row) if cluster_row else None
    golongan_ref = next((g for g in golongan_service.REFERENSI_GOLONGAN if g["kode"] == pelanggan.get("gol")), None)
    distance_analysis = clustering.get_customer_distance_analysis(nosamb)

    return render_template(
        "detail_pelanggan.html",
        pelanggan=pelanggan,
        cluster_info=cluster_info,
        golongan_ref=golongan_ref,
        distance_analysis=distance_analysis,
    )


# ---------------------------------------------------------------------------
# CLEANING -- ringkasan pembersihan data
# ---------------------------------------------------------------------------
@app.route("/cleaning")
def cleaning():
    conn = get_connection()
    meta = conn.execute("SELECT * FROM analysis_meta WHERE id = 1").fetchone()
    n_raw = conn.execute("SELECT COUNT(*) FROM raw_data").fetchone()[0]
    n_outlier = conn.execute("SELECT COUNT(*) FROM raw_data WHERE is_outlier = 1").fetchone()[0]
    conn.close()
    meta = dict(meta) if meta else {}

    return render_template(
        "cleaning.html",
        meta=meta,
        n_raw=n_raw,
        n_outlier=n_outlier,
    )


# ---------------------------------------------------------------------------
# CENTROID AWAL & PROSES K-MEANS (iterasi manual)
# ---------------------------------------------------------------------------
@app.route("/centroid-awal")
def centroid_awal():
    status = get_pipeline_status()
    result = clustering.run_manual_kmeans_iterations(k=3) if status["has_norm"] else None
    return render_template("centroid_awal.html", has_normalized=status["has_norm"], result=result)


@app.route("/proses-kmeans")
def proses_kmeans():
    status = get_pipeline_status()
    result = clustering.run_manual_kmeans_iterations(k=3) if status["has_norm"] else None
    return render_template("proses_kmeans.html", has_normalized=status["has_norm"], result=result)


@app.route("/rekomendasi")
def rekomendasi():
    status = get_pipeline_status()
    summary = clustering.get_cluster_summary()

    # Rekomendasi per level cluster (Rendah/Sedang/Tinggi) -- dipakai baik
    # untuk kartu ringkasan per cluster, maupun kolom "Rekomendasi" pada
    # tabel per-pelanggan di bawahnya (Fitur 7).
    cluster_rekomendasi = {}
    recs = []
    for _, row in summary.iterrows():
        label = row["insight_label"] or ""
        level_pakai = "Sedang"
        level_tagihan = "Sedang"
        if "Tinggi" in label:
            level_pakai = level_tagihan = "Tinggi"
        elif "Rendah" in label:
            level_pakai = level_tagihan = "Rendah"
        rec_text = REKOMENDASI_TEMPLATE.get(
            (level_pakai, level_tagihan),
            "Pantau perkembangan segmen ini secara berkala.",
        )
        cluster_rekomendasi[int(row["cluster_label"])] = rec_text
        recs.append({**row.to_dict(), "rekomendasi": rec_text})

    # ---------------------------------------------------------------
    # FITUR 7 (Tahap 2): tabel rekomendasi PER PELANGGAN, bukan hanya per
    # cluster -- Cluster | No Samb | Nama | Gol | Nama Golongan |
    # Karakteristik | Rekomendasi. Mendukung filter/search/sort/pagination
    # yang sama seperti halaman Hasil Cluster.
    # ---------------------------------------------------------------
    table_filters = {
        "cluster": request.args.get("cluster", "all"),
        "gol": request.args.get("gol", "all"),
        "nama_golongan": request.args.get("nama_golongan", "all"),
        "nama": request.args.get("nama", "").strip(),
        "nosamb": request.args.get("nosamb", "").strip(),
        "q": request.args.get("q", "").strip(),
    }
    table_sort = request.args.get("sort", "cluster_label")
    table_dir = request.args.get("dir", "asc")
    table_page = max(int(request.args.get("page", 1) or 1), 1)

    filter_options = pelanggan_query.get_filter_options() if status["has_cluster"] else {"clusters": [], "gols": [], "golongans": []}
    pelanggan_table = {"rows": [], "total": 0, "total_pages": 1, "page": 1}
    if status["has_cluster"]:
        pelanggan_table = pelanggan_query.query_pelanggan(table_filters, table_sort, table_dir, table_page, per_page=20)
        for r in pelanggan_table["rows"]:
            r["karakteristik"] = r.get("insight_label") or "-"
            r["rekomendasi"] = cluster_rekomendasi.get(r["cluster_label"], "Pantau perkembangan segmen ini secara berkala.")

    return render_template(
        "rekomendasi.html",
        has_cluster=status["has_cluster"],
        recs=recs,
        table_filters=table_filters,
        table_sort=table_sort,
        table_dir=table_dir,
        filter_options=filter_options,
        pelanggan_table=pelanggan_table,
    )


# ---------------------------------------------------------------------------
# EXPORT
# ---------------------------------------------------------------------------
def _export_filters_from_request():
    """Membaca filter aktif dari query string (?cluster=3&gol=D1&...) supaya
    export Excel/PDF hanya berisi data sesuai filter yang sedang dipakai
    user di halaman Hasil Cluster / Rekomendasi (Fitur 8)."""
    return {
        "cluster": request.args.get("cluster", "all"),
        "gol": request.args.get("gol", "all"),
        "nama_golongan": request.args.get("nama_golongan", "all"),
        "nama": request.args.get("nama", "").strip(),
        "nosamb": request.args.get("nosamb", "").strip(),
        "q": request.args.get("q", "").strip(),
    }


@app.route("/export/excel")
def export_excel():
    status = get_pipeline_status()
    if not status["has_cluster"]:
        flash("Belum ada hasil clustering untuk diexport.", "warning")
        return redirect(url_for("hasil_cluster"))
    filepath = export_service.export_to_excel(_export_filters_from_request())
    return send_file(filepath, as_attachment=True, download_name=os.path.basename(filepath))


@app.route("/export/pdf")
def export_pdf():
    status = get_pipeline_status()
    if not status["has_cluster"]:
        flash("Belum ada hasil clustering untuk diexport.", "warning")
        return redirect(url_for("hasil_cluster"))
    filepath = export_service.export_to_pdf(_export_filters_from_request())
    return send_file(filepath, as_attachment=True, download_name=os.path.basename(filepath))


# ---------------------------------------------------------------------------
# API kecil untuk tombol "Analisis Ulang" di dashboard (jalankan full pipeline)
# ---------------------------------------------------------------------------
@app.route("/api/run-full-pipeline", methods=["POST"])
def run_full_pipeline():
    status = get_pipeline_status()
    if not status["has_raw"]:
        return jsonify({"ok": False, "message": "Belum ada data mentah."}), 400

    preprocessing.run_normalization()
    clustering.validate_k(1, 10)
    k = int(request.json.get("k", 3)) if request.is_json else 3
    result = clustering.run_final_clustering(k)
    return jsonify({"ok": True, "result": result})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
