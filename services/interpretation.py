"""
services/interpretation.py
----------------------------
Helper untuk halaman "Interpretasi Cluster": memberi kategori Golongan
Konsumsi (Tinggi/Sedang/Rendah) berbasis ranking centroid, narasi per
cluster, dan narasi ringkasan gabungan untuk BAB IV skripsi.

Golongan Konsumsi di sini BERBEDA dengan "Golongan Pelanggan resmi PDAM"
(D1, D2, P1, P2, N1, N2, I, S, Pemerintah) yang berasal dari kebijakan
tarif PDAM -- Golongan Konsumsi adalah label hasil analisis cluster,
berdasar ranking centroid pemakaian antar cluster pada dataset yang di-upload.
"""

from services import clustering


def get_golongan_konsumsi_map():
    """
    Mengembalikan dict {cluster_label: "Konsumsi Tinggi/Sedang/Rendah"}
    berdasarkan ranking centroid_pakai_asli (fallback ke centroid_pakai
    ternormalisasi kalau nilai asli belum tersedia) tiap cluster:
    - Centroid terbesar   -> Konsumsi Tinggi
    - Centroid tengah     -> Konsumsi Sedang
    - Centroid terkecil   -> Konsumsi Rendah
    """
    from models.db import get_connection
    conn = get_connection()
    rows = conn.execute("SELECT * FROM cluster_centroids ORDER BY cluster_label").fetchall()
    conn.close()

    rows = [dict(r) for r in rows]
    if not rows:
        return {}

    def sort_key(r):
        return r["centroid_pakai_asli"] if r.get("centroid_pakai_asli") is not None else r["centroid_pakai"]

    ranked = sorted(rows, key=sort_key)
    n = len(ranked)

    result = {}
    for i, r in enumerate(ranked):
        if n == 1:
            kategori = "Konsumsi Sedang"
        elif i == n - 1:
            kategori = "Konsumsi Tinggi"
        elif i == 0:
            kategori = "Konsumsi Rendah"
        else:
            kategori = "Konsumsi Sedang"
        result[r["cluster_label"]] = kategori

    return result


CLUSTER_NARRATIVE_TEMPLATE = {
    "Konsumsi Tinggi": (
        "Cluster ini terdiri dari pelanggan dengan tingkat konsumsi air paling tinggi "
        "dibanding cluster lain, ditandai dengan rata-rata pemakaian dan tagihan yang besar. "
        "Kelompok ini menjadi kelompok prioritas dalam pengelolaan distribusi air, karena "
        "kontribusinya terhadap total volume air yang disalurkan cukup signifikan."
    ),
    "Konsumsi Sedang": (
        "Cluster ini merupakan kelompok pelanggan dengan pola konsumsi normal dan relatif "
        "stabil dibanding kelompok lain. Umumnya mencerminkan pelanggan rumah tangga dengan "
        "kebutuhan air yang wajar untuk aktivitas sehari-hari."
    ),
    "Konsumsi Rendah": (
        "Cluster ini terdiri dari pelanggan dengan tingkat penggunaan air yang relatif rendah "
        "dibanding cluster lain. Kelompok ini dapat dijadikan bahan evaluasi lebih lanjut, "
        "misalnya untuk memeriksa kemungkinan meter tidak aktif atau pola pemakaian musiman."
    ),
}

CHARACTERISTIC_BULLETS = {
    "Konsumsi Tinggi": ["Pemakaian air tinggi", "Tagihan tinggi", "Total penggunaan besar"],
    "Konsumsi Sedang": ["Pemakaian air menengah", "Tagihan menengah", "Pola konsumsi stabil"],
    "Konsumsi Rendah": ["Pemakaian air rendah", "Tagihan rendah", "Potensi meter idle/musiman"],
}


def get_cluster_interpretations():
    """
    Mengembalikan list of dict, satu per cluster, berisi:
    cluster_label, golongan_konsumsi, jumlah_pelanggan, persentase,
    rata_avg_pakai, rata_avg_tagihan, centroid_pakai_asli, centroid_tagihan_asli,
    karakteristik (list bullet), narasi.
    """
    summary = clustering.get_cluster_summary()
    if summary.empty:
        return []

    golongan_map = get_golongan_konsumsi_map()

    results = []
    for _, row in summary.iterrows():
        golongan = golongan_map.get(int(row["cluster_label"]), "Konsumsi Sedang")
        results.append({
            "cluster_label": int(row["cluster_label"]),
            "golongan_konsumsi": golongan,
            "jumlah_pelanggan": int(row["jumlah_pelanggan"]),
            "persentase": row["persentase"],
            "rata_avg_pakai": row["rata_avg_pakai"],
            "rata_avg_tagihan": row["rata_avg_tagihan"],
            "rata_total_tagihan": row["rata_total_tagihan"],
            "rata_jumlah_periode": row["rata_jumlah_periode"],
            "centroid_pakai_asli": row.get("centroid_pakai_asli"),
            "centroid_tagihan_asli": row.get("centroid_tagihan_asli"),
            "karakteristik": CHARACTERISTIC_BULLETS.get(golongan, []),
            "narasi": CLUSTER_NARRATIVE_TEMPLATE.get(golongan, ""),
        })

    # Urutkan tampilan dari Konsumsi Tinggi -> Sedang -> Rendah, mengikuti
    # urutan penomoran contoh pada permintaan fitur (Cluster 1 = Tinggi, dst.)
    urutan = {"Konsumsi Tinggi": 0, "Konsumsi Sedang": 1, "Konsumsi Rendah": 2}
    results.sort(key=lambda r: urutan.get(r["golongan_konsumsi"], 9))
    return results


def generate_bab4_narrative():
    """
    Menghasilkan narasi otomatis ringkasan hasil clustering untuk BAB IV
    skripsi (dipicu oleh tombol "Lihat Interpretasi").
    """
    interpretations = get_cluster_interpretations()
    if not interpretations:
        return None

    from models.db import get_connection
    conn = get_connection()
    meta_row = conn.execute("SELECT * FROM analysis_meta WHERE id = 1").fetchone()
    conn.close()
    meta = dict(meta_row) if meta_row else None

    k = meta["k_final"] if meta else len(interpretations)
    silhouette = meta["silhouette_final"] if meta else None

    urutan_kata = ["pertama", "kedua", "ketiga", "keempat", "kelima", "keenam", "ketujuh", "kedelapan", "kesembilan", "kesepuluh"]

    lines = [f"Berdasarkan hasil proses K-Means diperoleh {k} cluster pelanggan."]
    for i, c in enumerate(interpretations):
        urutan = urutan_kata[i] if i < len(urutan_kata) else f"ke-{i+1}"
        kategori_singkat = c["golongan_konsumsi"].replace("Konsumsi ", "").lower()
        lines.append(
            f"Cluster {urutan} (Cluster {c['cluster_label']}) merupakan pelanggan dengan konsumsi {kategori_singkat}, "
            f"berjumlah {c['jumlah_pelanggan']} pelanggan ({c['persentase']}% dari total)."
        )

    if silhouette is not None:
        lines.append(
            f"Hasil evaluasi menggunakan Silhouette Score menunjukkan nilai {silhouette:.4f} pada K={k} "
            f"sehingga jumlah cluster tersebut dipilih sebagai jumlah cluster optimal."
        )
        kualitas = "cukup baik" if silhouette >= 0.25 else "perlu ditinjau lebih lanjut"
        lines.append(
            f"Dengan demikian hasil clustering dinilai {kualitas} untuk digunakan sebagai dasar analisis "
            f"segmentasi pelanggan."
        )

    return " ".join(lines)
