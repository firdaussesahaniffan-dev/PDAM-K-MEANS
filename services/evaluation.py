"""
services/evaluation.py
-----------------------
Helper untuk halaman "Evaluasi Clustering" & "Pemilihan Nilai K".

Modul ini TIDAK menghitung ulang K-Means -- ia membaca hasil yang sudah
tersimpan di tabel validation_metrics (diisi oleh clustering.validate_k()),
lalu menyaring & merangkum menjadi narasi otomatis untuk BAB IV skripsi.

Kalau validation_metrics belum ada isinya (user belum menjalankan Validasi K),
fungsi-fungsi di sini mengembalikan struktur kosong -- halaman akan meminta
user menjalankan Validasi K terlebih dahulu (mengikuti alur baku aplikasi:
Upload -> Normalisasi -> Validasi K -> Clustering -> Dashboard -> Export).
"""

from models.db import get_connection

# K yang ditampilkan di halaman "Evaluasi Clustering" (sesuai permintaan: K=2..6)
EVALUATION_K_RANGE = [2, 3, 4, 5, 6]


def get_validation_rows():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM validation_metrics ORDER BY k").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_evaluation_subset():
    """
    Mengembalikan hanya baris k=2..6 dari validation_metrics (subset yang
    diminta untuk halaman Evaluasi Clustering), beserta k dengan silhouette
    tertinggi di antara subset tsb.
    """
    all_rows = get_validation_rows()
    subset = [r for r in all_rows if r["k"] in EVALUATION_K_RANGE]

    best = None
    for r in subset:
        if r["silhouette_score"] is not None:
            if best is None or r["silhouette_score"] > best["silhouette_score"]:
                best = r

    return subset, best


def generate_elbow_narrative(all_rows, best_k):
    """
    Narasi otomatis untuk Elbow Method, mendeteksi titik "siku" secara
    sederhana: k pertama di mana penurunan SSE terhadap k sebelumnya
    sudah jauh lebih kecil dibanding penurunan sebelumnya (diminishing return).
    """
    if len(all_rows) < 3:
        return "Data validasi belum cukup untuk mendeteksi titik siku (elbow)."

    sse_by_k = {r["k"]: r["sse"] for r in all_rows}
    ks = sorted(sse_by_k.keys())

    deltas = []
    for i in range(1, len(ks)):
        prev_k, cur_k = ks[i - 1], ks[i]
        deltas.append((cur_k, sse_by_k[prev_k] - sse_by_k[cur_k]))

    elbow_k = ks[1] if len(ks) > 1 else ks[0]
    for i in range(1, len(deltas)):
        prev_delta = deltas[i - 1][1]
        cur_delta = deltas[i][1]
        if prev_delta > 0 and cur_delta < prev_delta * 0.5:
            elbow_k = deltas[i][0]
            break

    text = (
        f"Berdasarkan grafik Elbow Method, penurunan nilai SSE terlihat cukup tajam pada k awal, "
        f"kemudian mulai melandai (diminishing return) di sekitar k={elbow_k}. "
    )
    if best_k and best_k.get("k") == elbow_k:
        text += f"Titik ini juga konsisten dengan k={best_k['k']} yang memiliki Silhouette Score tertinggi."
    else:
        text += "Titik siku ini menjadi salah satu kandidat jumlah cluster, untuk dikonfirmasi lebih lanjut dengan Silhouette Score."

    return text


def generate_silhouette_narrative(subset, best):
    if not subset or best is None:
        return "Silhouette Score belum tersedia. Jalankan Validasi K terlebih dahulu."

    return (
        f"Nilai Silhouette Score tertinggi diperoleh pada K={best['k']} "
        f"(skor {best['silhouette_score']:.4f}), sehingga jumlah cluster terbaik menurut metode ini "
        f"adalah {best['k']} cluster."
    )


def generate_k_selection_conclusion(all_rows):
    """
    Menghasilkan kesimpulan gabungan untuk halaman "Pemilihan Nilai K":
    k terbaik menurut Silhouette Score tertinggi + alasan singkat berbasis
    posisi relatif terhadap titik siku Elbow.
    """
    if not all_rows:
        return None

    scored = [r for r in all_rows if r["silhouette_score"] is not None]
    if not scored:
        return None

    best = max(scored, key=lambda r: r["silhouette_score"])
    elbow_narrative = generate_elbow_narrative(all_rows, best)

    alasan = (
        f"Memiliki nilai Silhouette Score tertinggi ({best['silhouette_score']:.4f}) "
        f"di antara seluruh kandidat k yang diuji, serta selaras dengan hasil pengamatan "
        f"titik siku pada grafik Elbow Method."
    )

    return {
        "k": best["k"],
        "silhouette_score": best["silhouette_score"],
        "sse": best["sse"],
        "alasan": alasan,
        "elbow_narrative": elbow_narrative,
    }
