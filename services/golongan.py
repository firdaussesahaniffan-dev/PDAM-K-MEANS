"""
services/golongan.py
---------------------
Analisis hubungan antara Cluster (hasil K-Means) dan Golongan Pelanggan
resmi PDAM (kolom Gol/Nama Golongan pada data pelanggan).

PENTING: Golongan TIDAK dipakai sebagai variabel/fitur clustering (K-Means
hanya memakai 4 fitur numerik: Avg_Pakai, Avg_Tagihan, Total_Tagihan,
Jumlah_Periode). Analisis Golongan di sini dibuat SETELAH proses clustering
selesai, semata untuk memperkaya interpretasi hasil -- persis seperti
catatan di sheet ANALISIS_GOLONGAN pada Excel acuan.

Data referensi golongan (REFERENSI_GOLONGAN) diambil apa adanya dari kode
golongan yang benar-benar dipakai pada data pelanggan penelitian ini.
"""

import pandas as pd
from models.db import get_connection

# Referensi golongan pelanggan resmi PDAM, sesuai sheet REFERENSI_GOLONGAN
# pada Excel acuan penelitian ini.
REFERENSI_GOLONGAN = [
    {"kode": "SM", "nama": "Sosial Umum", "keterangan": "Fasilitas sosial umum: tempat ibadah, panti asuhan, dan fasilitas umum non-komersial"},
    {"kode": "SS", "nama": "Sosial Khusus", "keterangan": "Fasilitas sosial khusus: sekolah, yayasan, dan lembaga sosial dengan skala pemakaian lebih besar"},
    {"kode": "D1", "nama": "Rumah Tangga 1", "keterangan": "Kelompok dasar 1 - rumah tinggal sederhana"},
    {"kode": "D2", "nama": "Rumah Tangga 2", "keterangan": "Kelompok dasar 2 - rumah tinggal menengah"},
    {"kode": "D3", "nama": "Rumah Tangga 3", "keterangan": "Kelompok dasar 3 - rumah tinggal menengah atas"},
    {"kode": "D4", "nama": "Rumah Tangga 4", "keterangan": "Kelompok dasar 4 - rumah tinggal mewah/kompleks"},
    {"kode": "P1", "nama": "Niaga Kecil", "keterangan": "Usaha niaga skala kecil: toko, warung, usaha rumahan"},
    {"kode": "P2", "nama": "Niaga Menengah", "keterangan": "Usaha niaga skala menengah: ruko, kantor kecil-menengah"},
    {"kode": "P3", "nama": "Niaga Besar", "keterangan": "Usaha niaga skala besar: hotel, restoran, pusat perbelanjaan"},
    {"kode": "P4", "nama": "Industri", "keterangan": "Kegiatan industri dan pabrik"},
    {"kode": "KH", "nama": "Khusus", "keterangan": "Instansi pemerintah/kebutuhan khusus lainnya"},
]
GOLONGAN_ORDER = [g["kode"] for g in REFERENSI_GOLONGAN]


def get_cluster_golongan_crosstab():
    """
    Mengembalikan dict:
      {
        "kolom_golongan": [...kode golongan yang benar2 muncul di data, urut baku...],
        "rows": [ {"cluster": 0, "counts": {"D1": 23, ...}, "total": 181,
                    "dominan": {"kode":.., "nama":.., "jumlah":.., "persen":..}}, ... ],
        "total_per_golongan": {...},
        "grand_total": 1674,
      }
    Dipakai halaman Analisis Golongan. Mengembalikan struktur kosong kalau
    belum ada hasil cluster atau data belum punya kolom Gol.
    """
    conn = get_connection()
    df = pd.read_sql_query(
        """SELECT cr.cluster_label, rd.gol
           FROM cluster_results cr
           JOIN normalized_data nd ON cr.normalized_data_id = nd.id
           JOIN raw_data rd ON nd.raw_data_id = rd.id""",
        conn,
    )
    conn.close()

    if df.empty or df["gol"].isna().all():
        return None

    df["gol"] = df["gol"].fillna("Tidak Diketahui")
    present_gol = [g for g in GOLONGAN_ORDER if g in df["gol"].unique()]
    extra_gol = [g for g in df["gol"].unique() if g not in GOLONGAN_ORDER]
    kolom_golongan = present_gol + sorted(extra_gol)

    nama_map = {g["kode"]: g["nama"] for g in REFERENSI_GOLONGAN}

    rows = []
    for cluster_label, sub in df.groupby("cluster_label"):
        counts = sub["gol"].value_counts().to_dict()
        total = len(sub)
        dominan_kode = max(counts, key=counts.get)
        rows.append({
            "cluster": int(cluster_label),
            "counts": {g: int(counts.get(g, 0)) for g in kolom_golongan},
            "total": total,
            "dominan": {
                "kode": dominan_kode,
                "nama": nama_map.get(dominan_kode, dominan_kode),
                "jumlah": int(counts[dominan_kode]),
                "persen": round(counts[dominan_kode] / total * 100, 1),
            },
        })
    rows.sort(key=lambda r: r["cluster"])

    total_per_golongan = {g: int(df["gol"].value_counts().get(g, 0)) for g in kolom_golongan}

    # FITUR 4 (Tahap 2): bentuk tabel "flat" Cluster | Gol | Nama Golongan | Jumlah
    # Pelanggan, sesuai format eksplisit yang diminta -- turunan langsung dari
    # crosstab di atas, hanya baris dengan jumlah > 0 yang ditampilkan.
    flat_rows = []
    for row in rows:
        for kode in kolom_golongan:
            jumlah = row["counts"].get(kode, 0)
            if jumlah > 0:
                flat_rows.append({
                    "cluster": row["cluster"],
                    "gol": kode,
                    "nama_golongan": nama_map.get(kode, kode),
                    "jumlah": jumlah,
                })
    flat_rows.sort(key=lambda r: (r["cluster"], -r["jumlah"]))

    return {
        "kolom_golongan": kolom_golongan,
        "nama_map": nama_map,
        "rows": rows,
        "flat_rows": flat_rows,
        "total_per_golongan": total_per_golongan,
        "grand_total": len(df),
    }
