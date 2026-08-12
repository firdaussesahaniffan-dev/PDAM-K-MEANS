"""
services/golongan_info.py
---------------------------
Data referensi statis: golongan pelanggan resmi PDAM (Perumda Tirta Kencana
Kota Samarinda), dipakai di halaman "Golongan Pelanggan". Ini adalah
informasi kebijakan tarif PDAM, TERPISAH dari "Golongan Konsumsi" hasil
clustering (lihat services/interpretation.py) -- keduanya sengaja diberi
nama berbeda supaya tidak tertukar.

Catatan: dataset yang dipakai aplikasi ini (raw_data) TIDAK memiliki kolom
golongan pelanggan resmi (D1/D2/P1/dst), sehingga analisis hubungan
"Cluster vs Golongan Resmi" (fitur no. 6 pada spesifikasi) tidak bisa
dijalankan otomatis kecuali data dengan kolom golongan diunggah. Halaman
ini tetap disediakan sebagai referensi informasi baku bagi pembaca skripsi.
"""

GOLONGAN_LIST = [
    {
        "kode": "D1",
        "nama": "Kelompok Dasar 1",
        "deskripsi": "Rumah tangga kategori sangat sederhana atau masyarakat berpenghasilan rendah. "
                     "Biasanya memiliki tingkat konsumsi air yang rendah dan digunakan untuk kebutuhan "
                     "dasar rumah tangga.",
        "icon": "bi-house-door",
        "warna": "#2f6fed",
    },
    {
        "kode": "D2",
        "nama": "Kelompok Dasar 2",
        "deskripsi": "Rumah tangga kategori sederhana. Memiliki tingkat konsumsi air lebih tinggi "
                     "dibanding D1 namun masih termasuk kelompok rumah tangga dasar.",
        "icon": "bi-house",
        "warna": "#17b7a6",
    },
    {
        "kode": "P1",
        "nama": "Kelompok Penuh 1",
        "deskripsi": "Rumah tangga menengah ke atas, bangunan permanen, dan usaha komersial skala kecil. "
                     "Kelompok ini umumnya memiliki konsumsi air lebih tinggi dibanding kelompok dasar.",
        "icon": "bi-building",
        "warna": "#f0862c",
    },
    {
        "kode": "P2",
        "nama": "Kelompok Penuh 2",
        "deskripsi": "Rumah tangga besar atau bangunan dengan kebutuhan air tinggi.",
        "icon": "bi-buildings",
        "warna": "#e0473c",
    },
    {
        "kode": "N1",
        "nama": "Golongan Niaga Kecil",
        "deskripsi": "Digunakan oleh toko, warung, kios, usaha mikro dan usaha kecil.",
        "icon": "bi-shop",
        "warna": "#8e5ce8",
    },
    {
        "kode": "N2",
        "nama": "Golongan Niaga Besar",
        "deskripsi": "Digunakan oleh hotel, restoran besar, pusat perbelanjaan dan usaha menengah "
                     "hingga besar.",
        "icon": "bi-shop-window",
        "warna": "#d81b60",
    },
    {
        "kode": "I",
        "nama": "Golongan Industri",
        "deskripsi": "Digunakan oleh pelanggan industri yang memanfaatkan air dalam proses produksi.",
        "icon": "bi-gear-fill",
        "warna": "#546e7a",
    },
    {
        "kode": "S",
        "nama": "Golongan Sosial",
        "deskripsi": "Digunakan oleh rumah ibadah, yayasan, sekolah sosial, panti asuhan dan fasilitas "
                     "pelayanan masyarakat.",
        "icon": "bi-heart-fill",
        "warna": "#27ae60",
    },
    {
        "kode": "Pemerintah",
        "nama": "Golongan Pemerintah",
        "deskripsi": "Digunakan oleh instansi pemerintah serta fasilitas umum milik pemerintah.",
        "icon": "bi-bank",
        "warna": "#1e3a5f",
    },
]


def get_golongan_list():
    return GOLONGAN_LIST
