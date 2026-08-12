"""
services/export.py
--------------------
Membuat file laporan hasil clustering untuk lampiran skripsi:
- export_to_excel(): 2 sheet -> "Data Hasil Cluster" & "Ringkasan Cluster"
- export_to_pdf():   ringkasan cluster + tabel dalam bentuk PDF (reportlab)
"""

import os
import datetime
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

from models.db import get_connection
from services.clustering import get_cluster_summary
from services import pelanggan_query

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)


def _get_detail_df(filters=None):
    """
    Mengambil data detail pelanggan hasil cluster, sesuai FILTER yang aktif
    (Fitur 8 -- Export mengikuti filter). Kalau tidak ada filter aktif,
    hasilnya identik dengan seluruh data hasil cluster seperti sebelumnya
    (urutan per cluster, lalu nama).
    """
    df = pelanggan_query.query_pelanggan_all(filters)
    df = df.rename(columns={
        "nosamb": "No. Sambungan",
        "nama": "Nama Pelanggan",
        "alamat": "Alamat",
        "gol": "Gol",
        "nama_golongan": "Nama Golongan",
        "avg_pakai": "Avg Pakai",
        "avg_tagihan": "Avg Tagihan",
        "total_tagihan": "Total Tagihan",
        "jumlah_periode": "Jumlah Periode",
        "cluster_label": "Cluster",
        "insight_label": "Karakteristik Cluster",
    })
    if "Cluster" in df.columns:
        df["Cluster"] = df["Cluster"] + 1
    return df


def export_to_excel(filters=None) -> str:
    """
    Membuat file Excel berisi data detail hasil cluster + ringkasan tiap cluster.

    FITUR 8 (Tahap 2): jika `filters` diisi (mis. {"cluster": "3"}), sheet
    "Data Hasil Cluster" HANYA berisi pelanggan yang sesuai filter tsb --
    tanpa filter, hasilnya tetap sama seperti sebelumnya (seluruh pelanggan).
    """
    detail_df = _get_detail_df(filters)
    summary_df = get_cluster_summary()

    filename = f"hasil_cluster_pdam_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    filepath = os.path.join(EXPORT_DIR, filename)

    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        detail_df.to_excel(writer, sheet_name="Data Hasil Cluster", index=False)
        summary_export_df = summary_df.rename(columns={
            "cluster_label": "Cluster",
            "jumlah_pelanggan": "Jumlah Pelanggan",
            "rata_avg_pakai": "Rata-rata Avg Pakai",
            "rata_avg_tagihan": "Rata-rata Avg Tagihan",
            "rata_total_tagihan": "Rata-rata Total Tagihan",
            "rata_jumlah_periode": "Rata-rata Jumlah Periode",
            "insight_label": "Insight",
            "persentase": "Persentase (%)",
        })
        if "Cluster" in summary_export_df.columns:
            summary_export_df["Cluster"] = summary_export_df["Cluster"] + 1
        summary_export_df.to_excel(writer, sheet_name="Ringkasan Cluster", index=False)

    return filepath


def export_to_pdf(filters=None) -> str:
    """
    Membuat file PDF berisi ringkasan hasil clustering (untuk lampiran skripsi).

    FITUR 8 (Tahap 2): jika `filters` diisi, ditambahkan tabel detail
    pelanggan yang sesuai filter tsb (mis. hanya Cluster 3) setelah tabel
    ringkasan -- tanpa filter, PDF tetap berisi ringkasan seperti sebelumnya.
    """
    summary_df = get_cluster_summary()
    filters_active = pelanggan_query.has_active_filters(filters)
    detail_df = _get_detail_df(filters) if filters_active else None

    filename = f"laporan_cluster_pdam_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    filepath = os.path.join(EXPORT_DIR, filename)

    doc = SimpleDocTemplate(filepath, pagesize=landscape(A4), topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("Laporan Hasil Segmentasi Pelanggan PDAM (K-Means Clustering)", styles["Title"]))
    elements.append(Paragraph(
        f"Tanggal dibuat: {datetime.datetime.now().strftime('%d %B %Y, %H:%M')}", styles["Normal"]
    ))
    if filters_active:
        elements.append(Paragraph(
            "Laporan ini difilter sesuai pilihan pada halaman aplikasi (lihat tabel detail pelanggan di bawah).",
            styles["Normal"],
        ))
    elements.append(Spacer(1, 0.5 * cm))

    header = ["Cluster", "Jumlah Pelanggan", "Persentase (%)", "Rata-rata Pakai",
              "Rata-rata Tagihan", "Rata-rata Total Tagihan", "Rata-rata Periode", "Insight"]
    data = [header]
    for _, row in summary_df.iterrows():
        data.append([
            f"Cluster {int(row['cluster_label']) + 1}",
            int(row["jumlah_pelanggan"]),
            row["persentase"],
            round(row["rata_avg_pakai"], 2),
            round(row["rata_avg_tagihan"], 2),
            round(row["rata_total_tagihan"], 2),
            round(row["rata_jumlah_periode"], 2),
            row["insight_label"],
        ])

    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(table)

    if detail_df is not None and not detail_df.empty:
        elements.append(Spacer(1, 0.8 * cm))
        elements.append(Paragraph("Detail Pelanggan Sesuai Filter", styles["Heading2"]))
        elements.append(Spacer(1, 0.3 * cm))

        cols = ["No. Sambungan", "Nama Pelanggan", "Gol", "Nama Golongan",
                "Avg Pakai", "Avg Tagihan", "Total Tagihan", "Jumlah Periode", "Cluster"]
        cols = [c for c in cols if c in detail_df.columns]
        detail_data = [cols]
        for _, row in detail_df.iterrows():
            detail_data.append([row.get(c, "") for c in cols])

        detail_table = Table(detail_data, repeatRows=1)
        detail_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        elements.append(detail_table)

    doc.build(elements)
    return filepath
