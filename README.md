# PDAM Baqa — Aplikasi Segmentasi Pelanggan (K-Means Clustering)

Aplikasi web Flask + SQLite untuk Tugas Akhir: segmentasi pelanggan PDAM
menggunakan algoritma K-Means Clustering. Seluruh proses (normalisasi,
validasi jumlah cluster, clustering final) dijalankan **live** dari data
mentah yang diupload — bukan data statis.

## Cara Menjalankan

1. **Install Python 3.10+** (cek dengan `python3 --version`)

2. **Buat virtual environment (opsional tapi disarankan)**
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi**
   ```bash
   python app.py
   ```

5. **Buka browser** ke `http://localhost:5000`

   > Pastikan komputer terhubung internet saat membuka aplikasi di browser,
   > karena Bootstrap 5, Bootstrap Icons, dan Chart.js dimuat dari CDN
   > (cdnjs.cloudflare.com). Ini tidak memengaruhi proses data/clustering
   > yang semuanya berjalan lokal di server Flask Anda.

## Alur Penggunaan

1. **Upload Data** — unggah file CSV/Excel data mentah pelanggan
   (kolom wajib: `Nosamb, Nama, Avg_Pakai, Avg_Tagihan, Total_Tagihan, Jumlah_Periode`).
   Belum punya data? Klik "Unduh Contoh Data" di halaman Upload untuk dataset dummy.
2. **Normalisasi** — jalankan normalisasi Min-Max (sklearn `MinMaxScaler`).
3. **Validasi Jumlah K** — jalankan KMeans k=1..10, lihat grafik Elbow Method & Silhouette Score.
4. **K-Means Clustering** — jalankan clustering final dengan k pilihan Anda (default 3),
   pilih 2 fitur untuk scatter plot.
5. **Rekomendasi** — lihat insight & rekomendasi tindakan otomatis tiap cluster.
6. **Export Excel / PDF** — unduh laporan hasil cluster untuk lampiran skripsi.
7. **Data Pelanggan** — lihat & cari seluruh data mentah yang tersimpan.
8. **Manajemen User** — kelola daftar pengguna aplikasi (CRUD sederhana).

## Validasi Hasil vs Tabel Referensi Excel

Parameter KMeans di seluruh aplikasi ini **sudah dikunci** sesuai acuan skripsi Anda
(lihat `services/clustering.py` -> `KMEANS_PARAMS`):

```python
KMEANS_PARAMS = dict(init="k-means++", n_init=10, random_state=42)
```

Untuk memvalidasi: upload data yang **persis sama** dengan sheet `DATA_CLUSTER`
di Excel Anda, lalu bandingkan tabel SSE & Silhouette Score di halaman
**Validasi Jumlah K** dengan tabel referensi Anda. Jika berbeda signifikan, cek:
- Apakah semua baris data ter-upload (tidak ada yang terpotong/duplikat)?
- Apakah kolom fitur tidak tertukar urutannya?
- Apakah ada baris dengan nilai kosong yang otomatis di-skip saat upload (lihat
  pesan notifikasi setelah upload)?

## Struktur Folder

```
pdam_kmeans_app/
├── app.py                     # Routing utama Flask
├── models/db.py                # Skema & koneksi SQLite
├── services/
│   ├── preprocessing.py       # Baca file upload + normalisasi Min-Max
│   ├── clustering.py          # Validasi k, KMeans final, insight otomatis
│   └── export.py              # Export ke Excel & PDF
├── static/{css,js,uploads}/
├── templates/                 # base, dashboard, upload, normalisasi,
│                               #   validasi_k, hasil_cluster, rekomendasi,
│                               #   data_pelanggan, manajemen_user
├── data/pdam.db                # Database SQLite (dibuat otomatis saat run pertama)
├── exports/                   # File hasil export Excel/PDF tersimpan di sini
└── requirements.txt
```

## Catatan

- Setiap kali Anda upload dataset baru, seluruh hasil analisis lama (normalisasi,
  validasi k, clustering) otomatis direset — aplikasi ini didesain untuk satu
  dataset aktif dalam satu waktu, sesuai alur skripsi (upload -> ... -> hasil).
- Kode diberi komentar di tiap fungsi penting supaya mudah dipahami saat sidang.
