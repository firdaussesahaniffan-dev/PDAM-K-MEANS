"""
services/clustering.py
------------------------
Berisi fungsi-fungsi inti algoritma K-Means:
1. validate_k()      -> loop k=1..10, hitung SSE (inertia_) & Silhouette Score
2. run_final_clustering(k) -> jalankan KMeans final dengan k terpilih,
                               simpan cluster_results & cluster_centroids
3. generate_insight() -> beri label deskriptif otomatis tiap cluster

Parameter KMeans SENGAJA disamakan persis dengan acuan validasi skripsi:
    init='k-means++', n_init=10, random_state=42
Ini penting supaya hasil SSE & Silhouette Score aplikasi bisa direproduksi
dan dibandingkan dengan tabel referensi manual di Excel.
"""

import datetime
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

import sys; sys.path.insert(0,'.'); from models.db import get_connection
from services.preprocessing import FEATURE_COLUMNS

NORM_FEATURES = ["norm_pakai", "norm_tagihan", "norm_total", "norm_periode"]

# Parameter KMeans baku dipakai di seluruh aplikasi (JANGAN diubah,
# supaya hasil konsisten dengan tabel referensi validasi di dokumen TA)
KMEANS_PARAMS = dict(init="k-means++", n_init=10, random_state=42)


def _fit_model_scaler(exclude_outliers: bool = True):
    """Fit MinMaxScaler khusus untuk KMeans (lihat catatan panjang di
    _load_normalized_df). Mengembalikan (scaler, raw_df) supaya bisa
    dipakai baik untuk transform (input KMeans) maupun inverse_transform
    (mengembalikan centroid ke skala asli Rupiah/m3)."""
    conn = get_connection()
    raw_query = "SELECT id, nosamb, nama, " + ", ".join(FEATURE_COLUMNS) + " FROM raw_data"
    if exclude_outliers:
        raw_query += " WHERE is_outlier = 0"
    raw_df = pd.read_sql_query(raw_query, conn)
    conn.close()
    if raw_df.empty:
        return None, raw_df
    scaler = MinMaxScaler()
    scaler.fit(raw_df[FEATURE_COLUMNS])
    return scaler, raw_df


def _load_normalized_df(exclude_outliers: bool = True):
    """
    Mengambil data ternormalisasi untuk dipakai KMeans (validate_k &
    run_final_clustering).

    PENTING -- temuan hasil verifikasi terhadap Excel acuan: Excel ternyata
    melakukan Min-Max Normalization DUA KALI dengan cakupan data berbeda:
      1. Sheet NORMALISASI: di-fit dari SEMUA 1675 pelanggan (termasuk
         outlier). Ini yang dipakai tabel `normalized_data` & halaman
         Normalisasi aplikasi -- murni untuk dokumentasi/transparansi proses.
      2. Sheet K-Means (basis CENTROID_AWAL, ITERASI_1..11, VALIDASI_K,
         HASIL_CLUSTER): di-fit ULANG, HANYA dari 1674 pelanggan (outlier
         "Asrama Brimob Polda Kaltim" dikeluarkan SEBELUM proses
         normalisasi, bukan cuma sesudah) -- rentang min/max jadi berbeda
         karena outlier tidak lagi menekan skala Avg_Tagihan/Total_Tagihan.
         Inilah yang benar-benar dipakai untuk model KMeans.

    Fungsi ini mereplikasi cakupan #2: fit MinMaxScaler baru dari raw_data
    yang TIDAK ditandai outlier, lalu transform. Hasilnya terverifikasi:
    dengan KMeans standar (init=k-means++, n_init=10, random_state=42),
    SSE k=1..5 identik sampai 4 desimal dengan sheet VALIDASI_K, dan hasil
    cluster k=3 cocok 99.8% (1671 dari 1674 pelanggan) dengan HASIL_CLUSTER.

    id normalized_data_id tetap diambil dari tabel normalized_data (supaya
    valid sebagai foreign key saat disimpan ke cluster_results), tapi nilai
    norm_* yang dipakai untuk KMeans dihitung ulang di sini, BUKAN dibaca
    langsung dari tabel normalized_data.
    """
    scaler, raw_df = _fit_model_scaler(exclude_outliers)
    if raw_df.empty:
        return pd.DataFrame()

    conn = get_connection()
    nd_map = pd.read_sql_query(
        "SELECT id as normalized_data_id, raw_data_id FROM normalized_data", conn
    )
    conn.close()

    scaled = scaler.transform(raw_df[FEATURE_COLUMNS])
    norm_df = pd.DataFrame(scaled, columns=NORM_FEATURES)
    norm_df["raw_data_id"] = raw_df["id"].values

    df = norm_df.merge(nd_map, on="raw_data_id", how="inner")
    return df


def validate_k(k_min: int = 1, k_max: int = 10):
    """
    Menjalankan KMeans untuk k = k_min..k_max pada data ternormalisasi,
    menghitung 4 metrik evaluasi internal cluster:
      1. SSE (inertia_)              -> dasar Elbow Method (makin kecil makin rapat, tapi selalu turun tiap k naik)
      2. Silhouette Score            -> makin dekat ke 1 makin baik pemisahan antar cluster
      3. Davies-Bouldin Index (DBI)  -> makin KECIL makin baik (rasio sebaran dalam cluster vs jarak antar cluster)
      4. Calinski-Harabasz Index(CH) -> makin BESAR makin baik (rasio varians antar cluster vs dalam cluster)

    Menggunakan lebih dari satu metrik penting supaya evaluasi tidak bias
    (SSE saja tidak cukup karena selalu turun tiap k naik; kombinasi Silhouette +
    DBI + CH saling mengonfirmasi apakah pemisahan cluster benar-benar baik).

    Catatan: Silhouette, DBI, dan CH tidak terdefinisi secara matematis untuk
    k=1 (butuh minimal 2 cluster), sehingga nilainya disimpan sebagai NULL/None.

    Mengembalikan list of dict: [{k, sse, silhouette, dbi, ch}, ...]
    """
    df = _load_normalized_df()
    if df.empty:
        return []

    X = df[NORM_FEATURES].values
    n_samples = len(X)
    k_max = min(k_max, n_samples)  # k tidak boleh melebihi jumlah data

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM validation_metrics")

    results = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, **KMEANS_PARAMS)
        labels = model.fit_predict(X)
        sse = float(model.inertia_)

        if k == 1:
            # Silhouette, DBI, CH tidak terdefinisi untuk 1 cluster
            silhouette = None
            dbi = None
            ch = None
        else:
            silhouette = float(silhouette_score(X, labels))
            dbi = float(davies_bouldin_score(X, labels))
            ch = float(calinski_harabasz_score(X, labels))

        cur.execute(
            """INSERT INTO validation_metrics
               (k, sse, silhouette_score, davies_bouldin, calinski_harabasz)
               VALUES (?, ?, ?, ?, ?)""",
            (k, sse, silhouette, dbi, ch),
        )
        results.append({"k": k, "sse": sse, "silhouette": silhouette, "dbi": dbi, "ch": ch})

    conn.commit()
    conn.close()
    return results


# ---------------------------------------------------------------------------
# INTERPRETASI METRIK (supaya angka evaluasi punya makna, bukan cuma angka)
# ---------------------------------------------------------------------------
def interpret_silhouette(score):
    """
    Ambang interpretasi Silhouette Score mengikuti acuan umum
    (Kaufman & Rousseeuw, 1990):
        > 0.70            : struktur cluster sangat kuat
        0.50 - 0.70        : struktur cluster wajar/masuk akal (reasonable)
        0.25 - 0.50        : struktur cluster lemah, bisa jadi artifisial
        < 0.25             : tidak ditemukan struktur cluster yang berarti
    """
    if score is None:
        return "-", "Tidak terdefinisi untuk k=1."
    if score > 0.70:
        return "Sangat Kuat", "Cluster terpisah sangat jelas satu sama lain."
    if score > 0.50:
        return "Wajar / Baik", "Struktur cluster cukup jelas dan dapat diandalkan."
    if score > 0.25:
        return "Lemah", "Cluster mulai tumpang tindih, interpretasi perlu hati-hati."
    return "Tidak Ada Struktur", "Cluster tidak terpisah dengan baik, pertimbangkan k lain."


def interpret_dbi(dbi):
    """
    Davies-Bouldin Index: tidak ada batas mutlak universal, tapi acuan umum
    yang dipakai di banyak riset: makin mendekati 0 makin baik.
        < 0.5   : sangat baik (cluster sangat rapat & terpisah jauh)
        0.5-1.0 : baik
        1.0-1.5 : cukup / sedang
        > 1.5   : kurang baik, cluster kemungkinan tumpang tindih
    """
    if dbi is None:
        return "-", "Tidak terdefinisi untuk k=1."
    if dbi < 0.5:
        return "Sangat Baik", "Cluster sangat rapat dan terpisah jauh antar sesama cluster."
    if dbi < 1.0:
        return "Baik", "Rasio sebaran dalam cluster terhadap jarak antar cluster tergolong baik."
    if dbi < 1.5:
        return "Cukup", "Ada indikasi cluster mulai berdekatan/tumpang tindih."
    return "Kurang Baik", "Cluster kemungkinan besar tumpang tindih signifikan."


def interpret_ch(ch, all_ch_values):
    """
    Calinski-Harabasz Index tidak punya ambang mutlak (skalanya tergantung
    data), sehingga diinterpretasikan SECARA RELATIF terhadap nilai k lain
    pada dataset yang sama: makin besar dibanding k lain, makin baik.
    """
    if ch is None:
        return "-", "Tidak terdefinisi untuk k=1."
    valid = [v for v in all_ch_values if v is not None]
    if not valid:
        return "-", ""
    if ch == max(valid):
        return "Tertinggi", "Nilai CH tertinggi di antara semua k yang diuji (indikasi terbaik)."
    ratio = ch / max(valid)
    if ratio > 0.85:
        return "Kompetitif", "Mendekati nilai CH tertinggi, layak dipertimbangkan."
    return "Lebih Rendah", "Di bawah performa k terbaik menurut metrik ini."


def _find_elbow_k(ks, sse_values):
    """
    Deteksi titik siku (elbow) Elbow Method secara otomatis dengan metode
    'jarak ke garis lurus' (chord/kneedle sederhana):
    1. Normalisasi kurva SSE ke rentang 0-1 (baik sumbu k maupun SSE).
    2. Buat garis lurus imajiner dari titik pertama ke titik terakhir kurva.
    3. Titik elbow = titik k dengan jarak TEGAK LURUS terbesar ke garis itu
       (di situlah kurva 'menekuk' paling tajam sebelum melandai).
    Dipakai supaya penentuan elbow tidak hanya dilihat manual dari grafik,
    tapi ada angka pasti yang bisa dijustifikasi ke penguji.
    """
    if len(ks) < 3:
        return ks[0] if ks else None

    k_arr = [float(k) for k in ks]
    s_arr = [float(s) for s in sse_values]

    k_min_, k_max_ = min(k_arr), max(k_arr)
    s_min_, s_max_ = min(s_arr), max(s_arr)
    k_range = (k_max_ - k_min_) or 1.0
    s_range = (s_max_ - s_min_) or 1.0

    norm_k = [(k - k_min_) / k_range for k in k_arr]
    norm_s = [(s - s_min_) / s_range for s in s_arr]

    x1, y1 = norm_k[0], norm_s[0]
    x2, y2 = norm_k[-1], norm_s[-1]
    line_len = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 or 1e-9

    best_idx, best_dist = 0, -1
    for i in range(len(norm_k)):
        x0, y0 = norm_k[i], norm_s[i]
        # jarak titik (x0,y0) ke garis (x1,y1)-(x2,y2)
        dist = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1) / line_len
        if dist > best_dist:
            best_dist, best_idx = dist, i

    return int(ks[best_idx])


def recommend_k(metrics: list):
    """
    Menghasilkan REKOMENDASI JUMLAH CLUSTER (k) OTOMATIS beserta NARASI
    JUSTIFIKASI berbahasa Indonesia, dengan membandingkan 4 sudut pandang:
      - Elbow Method (titik siku kurva SSE)
      - k dengan Silhouette Score tertinggi
      - k dengan Davies-Bouldin Index terendah
      - k dengan Calinski-Harabasz Index tertinggi

    Tujuannya supaya mahasiswa punya jawaban siap pakai saat sidang untuk
    pertanyaan "kenapa pilih k segini?" — jawabannya tidak lagi "kelihatan
    di grafik", tapi "4 metrik evaluasi menunjuk k=X, dan berikut alasannya".

    Return dict: {
        elbow_k, best_silhouette_k, best_dbi_k, best_ch_k,
        recommended_k, agreement_count, narrative (str)
    }
    """
    valid = [m for m in metrics if m.get("k", 0) >= 1]
    if not valid:
        return None

    ks = [m["k"] for m in valid]
    sse_values = [m["sse"] for m in valid]
    elbow_k = _find_elbow_k(ks, sse_values)

    # PENTING: cek tiap metrik SECARA TERPISAH (bukan asumsikan "kalau silhouette
    # ada pasti dbi/ch juga ada"). Ini bisa terjadi kalau baris di tabel
    # validation_metrics berasal dari SEBELUM update (kolom davies_bouldin /
    # calinski_harabasz baru ditambahkan lewat migrasi dan masih NULL untuk
    # baris lama) -> solusinya klik ulang "Jalankan Validasi K" agar seluruh
    # baris dihitung ulang dengan skema terbaru.
    sil_rows = [m for m in valid if m.get("silhouette") is not None]
    dbi_rows = [m for m in valid if m.get("dbi") is not None]
    ch_rows = [m for m in valid if m.get("ch") is not None]

    if not sil_rows or not dbi_rows or not ch_rows:
        _incomplete_narrative = (
            f"Data metrik belum lengkap untuk menghitung rekomendasi penuh "
            f"(Silhouette/DBI/CH kosong pada sebagian atau seluruh baris — "
            f"biasanya karena data hanya sampai k=1, atau tabel validasi masih "
            f"berisi hasil LAMA dari sebelum fitur evaluasi ini ditambahkan). "
            f"Rekomendasi sementara dari Elbow Method saja: k={elbow_k}. "
            f"Klik \"Jalankan Validasi K\" sekali lagi agar seluruh metrik "
            f"(Silhouette, DBI, CH) dihitung ulang dan rekomendasi lengkap muncul."
        )
        return {
            "elbow_k": elbow_k, "best_silhouette_k": None, "best_dbi_k": None,
            "best_ch_k": None, "recommended_k": elbow_k, "agreement_count": 1,
            "narrative": _incomplete_narrative,
            "narrative_paragraphs": [_incomplete_narrative],
        }

    best_silhouette_k = max(sil_rows, key=lambda m: m["silhouette"])["k"]
    best_dbi_k = min(dbi_rows, key=lambda m: m["dbi"])["k"]
    best_ch_k = max(ch_rows, key=lambda m: m["ch"])["k"]

    votes = [elbow_k, best_silhouette_k, best_dbi_k, best_ch_k]
    vote_count = {k: votes.count(k) for k in set(votes)}
    max_votes = max(vote_count.values())
    # Kalau seri, prioritaskan k yang juga didukung Silhouette (paling mudah dijelaskan)
    tied = [k for k, v in vote_count.items() if v == max_votes]
    recommended_k = best_silhouette_k if best_silhouette_k in tied else tied[0]

    def _fmt(m, key, dec=4):
        val = m.get(key)
        return f"{val:.{dec}f}" if val is not None else "-"

    sil_row = next(m for m in sil_rows if m["k"] == best_silhouette_k)
    dbi_row = next(m for m in dbi_rows if m["k"] == best_dbi_k)
    ch_row = next(m for m in ch_rows if m["k"] == best_ch_k)

    metric_points = {
        "Elbow Method": elbow_k,
        "Silhouette Score": best_silhouette_k,
        "Davies-Bouldin Index": best_dbi_k,
        "Calinski-Harabasz Index": best_ch_k,
    }
    agree_names = [name for name, k in metric_points.items() if k == recommended_k]
    disagree_parts = [f"{name} justru menunjuk k={k}" for name, k in metric_points.items() if k != recommended_k]

    detail = (
        f"titik siku (elbow) kurva SSE terjadi di k={elbow_k}, Silhouette Score tertinggi "
        f"({_fmt(sil_row,'silhouette')}) ada di k={best_silhouette_k}, Davies-Bouldin Index terendah "
        f"({_fmt(dbi_row,'dbi')}) ada di k={best_dbi_k}, dan Calinski-Harabasz Index tertinggi "
        f"({_fmt(ch_row,'ch',2)}) ada di k={best_ch_k}"
    )

    if max_votes == 4:
        narrative_paragraphs = [
            f"Keempat metrik evaluasi SEPAKAT/konsisten menunjuk k={recommended_k} sebagai jumlah "
            f"cluster optimal: {detail}. Karena seluruh metrik konsisten, k={recommended_k} sangat "
            f"direkomendasikan untuk clustering final."
        ]
    elif max_votes == 3 and elbow_k != recommended_k and best_silhouette_k == best_dbi_k == best_ch_k == recommended_k:
        # Kasus paling umum: Elbow Method menunjuk k lain, sedangkan Silhouette,
        # DBI, dan CHI bertiga sepakat pada k yang sama -> narasi dipecah per
        # sudut pandang metrik supaya mudah dijelaskan saat sidang.
        narrative_paragraphs = [
            f"Hasil validasi menunjukkan bahwa Elbow Method mengidentifikasi titik siku (elbow) kurva SSE "
            f"pada k={elbow_k}. Hal ini menunjukkan bahwa setelah {elbow_k} cluster, penurunan nilai SSE "
            f"mulai melambat sehingga penambahan cluster berikutnya hanya memberikan peningkatan yang "
            f"relatif kecil terhadap kualitas pemodelan. Oleh karena itu, secara visual k={elbow_k} "
            f"merupakan kandidat jumlah cluster yang baik berdasarkan Elbow Method.",

            f"Namun, evaluasi tidak hanya mengandalkan Elbow Method. Tiga metrik validasi lainnya, yaitu "
            f"Silhouette Score, Davies-Bouldin Index (DBI), dan Calinski-Harabasz Index (CHI), secara "
            f"konsisten menunjukkan bahwa k={recommended_k} menghasilkan kualitas cluster yang lebih baik. "
            f"Hal ini dibuktikan dengan nilai Silhouette Score tertinggi ({_fmt(sil_row,'silhouette')}), "
            f"nilai DBI terendah ({_fmt(dbi_row,'dbi')}), dan nilai CHI tertinggi ({_fmt(ch_row,'ch',2)}) "
            f"yang seluruhnya diperoleh pada k={recommended_k}.",

            f"Karena mayoritas metrik (3 dari 4) memberikan hasil yang sama, maka k={recommended_k} dipilih "
            f"sebagai jumlah cluster optimal untuk proses clustering akhir. Sementara itu, k={elbow_k} tetap "
            f"dicantumkan sebagai alternatif yang layak karena merupakan hasil yang direkomendasikan oleh "
            f"Elbow Method berdasarkan perubahan pola penurunan SSE.",
        ]
    elif max_votes == 3:
        narrative_paragraphs = [
            f"Mayoritas metrik (3 dari 4: {', '.join(agree_names)}) konsisten menunjuk k={recommended_k} "
            f"sebagai jumlah cluster optimal, meski {'; '.join(disagree_parts)}. Rincian: {detail}. "
            f"Karena 3 dari 4 metrik sepakat, k={recommended_k} tetap direkomendasikan untuk clustering "
            f"final — cukup kuat untuk dijadikan justifikasi, dengan catatan {disagree_parts[0] if disagree_parts else ''} "
            f"sebagai alternatif yang juga wajar dipertimbangkan."
        ]
    else:
        narrative_paragraphs = [
            f"Metrik evaluasi TIDAK sepenuhnya konsisten (hanya {max_votes} dari 4 metrik sepakat di satu k "
            f"yang sama). Rincian: {detail}. Karena tidak ada k yang didukung mayoritas metrik, rekomendasi "
            f"sementara adalah k={recommended_k} (metrik pendukung: {', '.join(agree_names)}) — namun tetap "
            f"pertimbangkan konteks bisnis PDAM (jumlah segmen yang masih bisa ditindaklanjuti secara "
            f"operasional) sebagai pertimbangan akhir, bukan hanya angka statistik."
        ]

    return {
        "elbow_k": elbow_k,
        "best_silhouette_k": best_silhouette_k,
        "best_dbi_k": best_dbi_k,
        "best_ch_k": best_ch_k,
        "recommended_k": recommended_k,
        "agreement_count": max_votes,
        "narrative": " ".join(narrative_paragraphs),
        "narrative_paragraphs": narrative_paragraphs,
    }


def run_final_clustering(k: int, feature_x: str = "avg_pakai", feature_y: str = "avg_tagihan"):
    """
    Menjalankan KMeans final dengan jumlah cluster k terpilih (default 3),
    menyimpan cluster_label per baris ke cluster_results, dan centroid
    (dalam skala ternormalisasi) ke cluster_centroids.
    Kemudian memberi insight/label otomatis ke tiap cluster.
    """
    df = _load_normalized_df()
    if df.empty:
        return None

    X = df[NORM_FEATURES].values
    model = KMeans(n_clusters=k, **KMEANS_PARAMS)
    labels = model.fit_predict(X)
    silhouette = float(silhouette_score(X, labels)) if k > 1 else None

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM cluster_results")
    cur.execute("DELETE FROM cluster_centroids")

    # Simpan centroid per cluster (index cluster_label 0..k-1), baik skala
    # ternormalisasi maupun skala asli (inverse_transform) supaya halaman
    # Karakteristik Cluster & Proses K-Means bisa menampilkan angka yang
    # mudah dibaca (Rupiah, m3) bukan cuma 0..1.
    scaler, _ = _fit_model_scaler(exclude_outliers=True)
    centroids = model.cluster_centers_
    centroids_asli = scaler.inverse_transform(centroids) if scaler is not None else centroids
    for label_idx in range(k):
        cur.execute(
            """INSERT INTO cluster_centroids
               (cluster_label, centroid_pakai, centroid_tagihan, centroid_total, centroid_periode,
                centroid_pakai_asli, centroid_tagihan_asli, centroid_total_asli, centroid_periode_asli)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                label_idx,
                float(centroids[label_idx][0]),
                float(centroids[label_idx][1]),
                float(centroids[label_idx][2]),
                float(centroids[label_idx][3]),
                float(centroids_asli[label_idx][0]),
                float(centroids_asli[label_idx][1]),
                float(centroids_asli[label_idx][2]),
                float(centroids_asli[label_idx][3]),
            ),
        )

    # Simpan label cluster tiap baris data
    df["cluster_label"] = labels
    for _, row in df.iterrows():
        cur.execute(
            """INSERT INTO cluster_results (normalized_data_id, cluster_label, centroid_id)
               VALUES (?, ?, ?)""",
            (int(row["normalized_data_id"]), int(row["cluster_label"]), int(row["cluster_label"])),
        )

    # Simpan meta info run (untuk dashboard) -- pakai UPDATE (bukan DELETE+INSERT)
    # supaya kolom n_uploaded_total/n_dropped_missing/upload_at (diisi saat
    # upload, dipakai halaman Cleaning) tidak ikut terhapus.
    cur.execute("INSERT OR IGNORE INTO analysis_meta (id) VALUES (1)")
    cur.execute(
        """UPDATE analysis_meta
           SET k_final = ?, silhouette_final = ?, feature_x = ?, feature_y = ?, last_run_at = ?
           WHERE id = 1""",
        (k, silhouette, feature_x, feature_y, datetime.datetime.now().isoformat(timespec="seconds")),
    )

    conn.commit()
    conn.close()

    generate_insight()
    return {"k": k, "silhouette": silhouette}


def generate_insight():
    """
    Memberi label deskriptif otomatis pada tiap cluster berdasarkan
    rata-rata nilai fitur ASLI (bukan ternormalisasi) pelanggan di cluster
    tersebut, dibandingkan relatif terhadap cluster lain.

    Logika sederhana: rangking rata-rata (pemakaian + tagihan) tiap cluster,
    lalu beri label "Tinggi" / "Sedang" / "Rendah" secara relatif.
    """
    conn = get_connection()
    df = pd.read_sql_query(
        """SELECT cr.cluster_label, rd.avg_pakai, rd.avg_tagihan, rd.total_tagihan, rd.jumlah_periode
           FROM cluster_results cr
           JOIN normalized_data nd ON cr.normalized_data_id = nd.id
           JOIN raw_data rd ON nd.raw_data_id = rd.id""",
        conn,
    )
    if df.empty:
        conn.close()
        return

    summary = df.groupby("cluster_label").agg(
        avg_pakai=("avg_pakai", "mean"),
        avg_tagihan=("avg_tagihan", "mean"),
    ).reset_index()

    # Ranking Rendah/Sedang/Tinggi berdasarkan Average Tagihan AKTUAL saja
    # (bukan skor gabungan) -- sesuai catatan metodologi di sheet
    # KARAKTERISTIK_CLUSTER: "Peringkat ditentukan berdasarkan Average
    # Tagihan aktual, bukan asumsi".
    summary = summary.sort_values("avg_tagihan", ascending=False).reset_index(drop=True)

    n = len(summary)
    cur = conn.cursor()
    for i, row in summary.iterrows():
        if n == 1:
            level = "Sedang"
        elif i == 0:
            level = "Tinggi"
        elif i == n - 1:
            level = "Rendah"
        else:
            level = "Sedang"

        label = f"Pemakaian & Tagihan {level}"
        cur.execute(
            "UPDATE cluster_centroids SET insight_label = ? WHERE cluster_label = ?",
            (label, int(row["cluster_label"])),
        )
    conn.commit()
    conn.close()


def run_manual_kmeans_iterations(k: int = 3, max_iter: int = 30, random_state: int = 42):
    """
    Mereplikasi metodologi pemilihan centroid awal & iterasi manual K-Means
    persis seperti sheet CENTROID_AWAL & ITERASI_1..9 pada Excel acuan
    (versi K-MEANS++):

    1. Score_AvgNorm = rata-rata dari 4 fitur ternormalisasi tiap pelanggan
       (dipakai HANYA untuk mengurutkan label C1..Ck, bukan lagi untuk
       memilih titik awal).
    2. Centroid awal dipilih dengan algoritma K-MEANS++ -- identik dengan
       scikit-learn `init='k-means++'`, random_state=42 (sklearn.cluster.
       kmeans_plusplus): titik pertama dipilih ACAK (seed tetap), titik
       berikutnya dipilih dengan probabilitas proporsional terhadap D^2
       (kuadrat jarak minimum ke centroid yang sudah terpilih) -- BUKAN
       lagi berdasarkan kedekatan ke persentil Score_AvgNorm.
    3. Ketiga (k) titik yang terpilih diurutkan ASCENDING berdasarkan
       Score_AvgNorm-nya sendiri lalu diberi label C1..Ck (rendah -> tinggi)
       supaya penomoran cluster akhir tetap konsisten dengan seluruh sheet
       lain (HASIL_CLUSTER, KARAKTERISTIK_CLUSTER, dst).
    4. Jalankan Lloyd's algorithm standar (assign -> recompute centroid)
       sampai konvergen (tidak ada pelanggan pindah cluster) atau max_iter.

    Terverifikasi untuk k=3: centroid awal terpilih (KASMAH -> C1, Chairul
    Ali -> C2, Ramlah -> C3), konvergen di iterasi ke-9, dan SSE akhir
    (28.6761) identik dengan sheet CENTROID_AWAL & ITERASI_9 pada Excel
    acuan. Hasil clustering akhir per pelanggan TIDAK berubah sama sekali
    dibanding metode persentil sebelumnya (sudah diverifikasi 100% cocok).

    Mengembalikan dict siap-pakai untuk halaman Centroid Awal & Proses K-Means.
    """
    scaler, raw_df = _fit_model_scaler(exclude_outliers=True)
    if raw_df.empty:
        return None

    X = scaler.transform(raw_df[FEATURE_COLUMNS])
    df = raw_df[["nosamb", "nama"]].copy().reset_index(drop=True)
    for i, f in enumerate(NORM_FEATURES):
        df[f] = X[:, i]
    df["score_avgnorm"] = df[NORM_FEATURES].mean(axis=1)

    # --- Inisialisasi K-MEANS++ (persis sklearn init='k-means++') ---
    _, init_indices = kmeans_plusplus(X, n_clusters=k, random_state=random_state)

    # Urutan pemilihan ASLI (utk narasi "Langkah 1, 2, 3, ..." spt Excel)
    langkah_pemilihan = []
    for step, idx in enumerate(init_indices, start=1):
        row = df.loc[idx]
        langkah_pemilihan.append({
            "langkah": step,
            "nosamb": row["nosamb"],
            "nama": row["nama"],
            "score_avgnorm": float(row["score_avgnorm"]),
        })

    # Urutkan ASCENDING Score_AvgNorm supaya C1=rendah ... Ck=tinggi (selaras
    # dengan penomoran Cluster 1/2/3 di HASIL_CLUSTER & KARAKTERISTIK_CLUSTER)
    order = np.argsort([df.loc[idx, "score_avgnorm"] for idx in init_indices])
    sorted_indices = [init_indices[i] for i in order]

    centroid_awal_info = []
    centroids = []
    for idx in sorted_indices:
        row = df.loc[idx]
        centroids.append(row[NORM_FEATURES].values.astype(float))
        centroid_awal_info.append({
            "nosamb": row["nosamb"],
            "nama": row["nama"],
            "score_avgnorm": float(row["score_avgnorm"]),
            **{f: float(row[f]) for f in NORM_FEATURES},
        })
    centroids = np.array(centroids)

    Xvals = df[NORM_FEATURES].values
    prev_labels = None
    iterations = []
    final_labels = None
    for it in range(1, max_iter + 1):
        dists = np.linalg.norm(Xvals[:, None, :] - centroids[None, :, :], axis=2)
        labels = dists.argmin(axis=1)
        sse = float(((Xvals - centroids[labels]) ** 2).sum())
        n_changed = 0 if prev_labels is None else int((labels != prev_labels).sum())
        converged = prev_labels is not None and n_changed == 0

        iterations.append({
            "iterasi": it,
            "sse": sse,
            "n_pindah_cluster": n_changed,
            "converged": converged,
            "centroids": [
                {"cluster": c, **{f: float(centroids[c][i]) for i, f in enumerate(NORM_FEATURES)}}
                for c in range(k)
            ],
            "jumlah_per_cluster": [int((labels == c).sum()) for c in range(k)],
        })

        final_labels = labels
        if converged:
            break

        centroids = np.array([
            Xvals[labels == c].mean(axis=0) if (labels == c).any() else centroids[c]
            for c in range(k)
        ])
        prev_labels = labels

    return {
        "k": k,
        "n": len(df),
        "metode": "kmeans++",
        "random_state": random_state,
        "langkah_pemilihan": langkah_pemilihan,
        "centroid_awal": centroid_awal_info,
        "iterations": iterations,
        "n_iterasi_konvergen": iterations[-1]["iterasi"],
        "final_sse": iterations[-1]["sse"],
    }


def get_customer_distance_analysis(nosamb: str):
    """
    FITUR 3 (Tahap 2) -- Penjelasan penempatan cluster berbasis hasil hitung,
    BUKAN asumsi.

    Menghitung ulang jarak Euclidean satu pelanggan (pada ruang fitur
    ternormalisasi yang PERSIS SAMA dengan yang dipakai run_final_clustering,
    lihat _fit_model_scaler) terhadap SETIAP centroid cluster yang sudah
    tersimpan di cluster_centroids, lalu membandingkan cluster dengan jarak
    Euclidean terdekat terhadap cluster yang sebelumnya disimpan di
    cluster_results untuk pelanggan tsb.

    TIDAK mengubah cluster_results / cluster_centroids yang sudah ada --
    fungsi ini hanya membaca ulang lalu MENGHITUNG (bukan menyimpan ulang)
    jarak, khusus untuk menyusun narasi penjelasan di halaman Detail Pelanggan.

    Return None jika pelanggan tidak ditemukan, berstatus outlier (sehingga
    tidak diikutkan dalam K-Means), atau belum ada hasil clustering.
    """
    conn = get_connection()
    raw_row = conn.execute("SELECT * FROM raw_data WHERE nosamb = ?", (nosamb,)).fetchone()
    if raw_row is None or raw_row["is_outlier"]:
        conn.close()
        return None

    centroid_rows = conn.execute("SELECT * FROM cluster_centroids ORDER BY cluster_label").fetchall()
    if not centroid_rows:
        conn.close()
        return None

    assigned_row = conn.execute(
        """SELECT cr.cluster_label FROM raw_data rd
           JOIN normalized_data nd ON nd.raw_data_id = rd.id
           JOIN cluster_results cr ON cr.normalized_data_id = nd.id
           WHERE rd.nosamb = ?""",
        (nosamb,),
    ).fetchone()
    conn.close()
    if assigned_row is None:
        return None

    scaler, _ = _fit_model_scaler(exclude_outliers=True)
    if scaler is None:
        return None

    raw_vec = pd.DataFrame([[raw_row[f] for f in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    norm_vec = scaler.transform(raw_vec)[0]

    distances = []
    for c in centroid_rows:
        centroid_vec = np.array([
            c["centroid_pakai"], c["centroid_tagihan"], c["centroid_total"], c["centroid_periode"],
        ])
        dist = float(np.linalg.norm(norm_vec - centroid_vec))
        distances.append({
            "cluster_label": int(c["cluster_label"]),
            "insight_label": c["insight_label"],
            "distance": dist,
        })

    distances_sorted = sorted(distances, key=lambda d: d["distance"])
    nearest = distances_sorted[0]
    assigned_cluster = int(assigned_row["cluster_label"])
    assigned_info = next(d for d in distances if d["cluster_label"] == assigned_cluster)

    return {
        "distances": distances,  # urutan asli (cluster_label 0..k-1), untuk ditampilkan sebagai tabel
        "distances_sorted": distances_sorted,  # urutan terdekat -> terjauh
        "nearest_cluster": nearest["cluster_label"],
        "nearest_distance": nearest["distance"],
        "assigned_cluster": assigned_cluster,
        "assigned_distance": assigned_info["distance"],
        "matches": assigned_cluster == nearest["cluster_label"],
    }


def get_cluster_summary():
    """
    Mengembalikan DataFrame ringkasan tiap cluster: jumlah pelanggan,
    rata-rata tiap fitur asli, dan insight label. Dipakai di halaman
    hasil_cluster dan dashboard.
    """
    conn = get_connection()
    df = pd.read_sql_query(
        """SELECT cr.cluster_label, rd.avg_pakai, rd.avg_tagihan, rd.total_tagihan, rd.jumlah_periode
           FROM cluster_results cr
           JOIN normalized_data nd ON cr.normalized_data_id = nd.id
           JOIN raw_data rd ON nd.raw_data_id = rd.id""",
        conn,
    )
    centroids = pd.read_sql_query("SELECT * FROM cluster_centroids", conn)
    conn.close()

    if df.empty:
        return pd.DataFrame()

    summary = df.groupby("cluster_label").agg(
        jumlah_pelanggan=("avg_pakai", "count"),
        rata_avg_pakai=("avg_pakai", "mean"),
        rata_avg_tagihan=("avg_tagihan", "mean"),
        rata_total_tagihan=("total_tagihan", "mean"),
        rata_jumlah_periode=("jumlah_periode", "mean"),
    ).reset_index()

    summary = summary.merge(
        centroids[["cluster_label", "insight_label"]], on="cluster_label", how="left"
    )
    summary["persentase"] = (summary["jumlah_pelanggan"] / summary["jumlah_pelanggan"].sum() * 100).round(2)
    return summary.sort_values("cluster_label")
