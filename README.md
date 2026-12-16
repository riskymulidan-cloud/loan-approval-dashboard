# Dashboard Prediksi Persetujuan Pinjaman (Loan Approval)

Dashboard interaktif berbasis **Gradio** untuk menilai kelayakan pengajuan pinjaman
menggunakan **Random Forest Classifier**.

Proyek UAS mata kuliah **Lab Teknologi Keuangan**, Departemen Manajemen,
Fakultas Ekonomika dan Bisnis, Universitas Diponegoro.

| | |
|---|---|
| Nama | Risky Mulidan |
| NIM | 12010223140073 |
| Mata kuliah | Lab Teknologi Keuangan |
| Tahun | 2026 |
| Notebook (Google Colab) | https://colab.research.google.com/drive/148njb6z6S9AZ1r4Asawku5R0Fliq_qTJ?usp=sharing |
| Demo (sementara) | https://483b9412e1584260dc.gradio.live/ |

---

## Tampilan dashboard

| Ringkasan | Prediksi Satu Pengajuan |
|---|---|
| ![Ringkasan](docs/screenshots/tab1_ringkasan_atas.jpg) | ![Profil baik](docs/screenshots/tab2_profil_baik.jpg) |

| Prediksi Massal | Evaluasi Model |
|---|---|
| ![Prediksi massal](docs/screenshots/tab3_prediksi_massal.jpg) | ![Evaluasi](docs/screenshots/tab4_evaluasi_atas.jpg) |

Tautan demo `gradio.live` bersifat sementara; jika sudah tidak aktif, jalankan ulang notebook di Colab.

---

## Tentang data

Dataset: **Loan Approval Prediction Dataset** (Kaggle, Archit Sharma) — 4.269 pengajuan, 12 kolom.

Nilai uang ditampilkan **apa adanya dalam Rupee (₹)**, tanpa dikonversi ke Rupiah. Alasannya:
konversi nominal hanya menyamakan nilai tukar dan **tidak menyesuaikan daya beli**, sehingga angka
hasil konversi akan terbaca seolah menggambarkan pasar kredit Indonesia padahal datanya berasal
dari India. Istilah dan label tetap berbahasa Indonesia agar mudah dipahami.

Skor **CIBIL** (300–900) adalah skor biro kredit India. Fungsinya **analog** dengan **SLIK OJK**
di Indonesia sebagai rekam jejak kredit, meskipun skalanya berbeda (SLIK memakai kolektibilitas 1–5).

Agar analisis tetap sahih lintas negara, model memakai dua **fitur rasio yang tidak bersatuan**,
yang nilainya identik di mata uang mana pun.

## Fitur model

11 kolom asli ditambah 3 fitur hasil rekayasa:

| Fitur turunan | Rumus | Makna |
|---|---|---|
| `total_aset` | jumlah 4 kolom aset | total jaminan pemohon |
| `rasio_pinjaman_penghasilan` | `loan_amount / income_annum` | beban utang terhadap penghasilan |
| `rasio_cakupan_aset` | `total_aset / loan_amount` | daya tutup aset atas pinjaman |

## Isi dashboard

1. **Ringkasan Data** — proporsi status, sebaran skor kredit, jumlah pinjaman, tingkat persetujuan per tenor, rasio pinjaman/penghasilan
2. **Cek Kelayakan Pinjaman** — prediksi satu pemohon, gauge peluang, catatan analis
3. **Prediksi Massal (CSV)** — unggah banyak pengajuan, unduh hasil, baris bersel kosong dilewati otomatis
4. **Evaluasi Model** — metrik, confusion matrix, feature importance, tabel validasi perhitungan

## Struktur proyek

```
loan-approval-dashboard/
├── README.md                  penjelasan proyek dan cara menjalankan
├── requirements.txt           daftar pustaka yang dibutuhkan
├── app.py                     versi skrip untuk deployment permanen
├── data/
│   └── loan_approval_dataset.csv
├── notebook/
│   └── Dashboard_Loan_Approval_Gradio.ipynb
└── docs/
    └── screenshots/           tangkapan layar tiap tab untuk laporan
```

## Cara menjalankan

### A. Google Colab (paling mudah)

1. Buka `notebook/Dashboard_Loan_Approval_Gradio.ipynb` di Google Colab
2. Unggah `loan_approval_dataset.csv` ke panel **Files**
3. Jalankan seluruh sel dari atas ke bawah (**Runtime → Run all**)
4. Link publik `*.gradio.live` muncul di bawah sel terakhir

Link tersebut **sementara** dan berlaku paling lama sekitar 1 minggu.

### B. Lokal

```bash
git clone https://github.com/riskymulidan-cloud/loan-approval-dashboard.git
cd loan-approval-dashboard
pip install -r requirements.txt
python app.py
```

Dashboard terbuka di `http://127.0.0.1:7860`.

### C. Hugging Face Spaces (demo permanen)

1. Buat Space baru, pilih SDK **Gradio**
2. Unggah `app.py`, `requirements.txt`, dan folder `data/`
3. Space otomatis membangun dan memberi URL permanen

## Validasi perhitungan

Notebook memuat sel khusus yang membandingkan angka dashboard dengan perhitungan manual:
tingkat persetujuan, akurasi `(TP+TN)/total`, precision, recall, serta satu prediksi yang dihitung
ulang dengan merata-ratakan keluaran 100 pohon satu per satu. Seluruh selisih harus bernilai 0.

## Keterbatasan

- Data bersifat statis, bukan real-time, dan merupakan dataset sintetis untuk pembelajaran
- Berasal dari India, sehingga pola absolutnya tidak mewakili pasar kredit Indonesia
- Evaluasi memakai satu kali pembagian 80:20, tanpa cross-validation maupun tuning hyperparameter
- Tidak ada autentikasi pengguna maupun penyimpanan basis data
