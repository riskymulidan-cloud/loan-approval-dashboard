"""
Dashboard Prediksi Persetujuan Pinjaman (Loan Approval)
Lab Teknologi Keuangan - Universitas Diponegoro

Versi skrip dari notebook Colab, untuk deployment permanen
(Hugging Face Spaces atau menjalankan secara lokal).

Jalankan:  python app.py
"""

import os
import gradio as gr
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

DATA_PATH = os.environ.get("DATA_PATH", "data/loan_approval_dataset.csv")

data = pd.read_csv(DATA_PATH)
data.columns = data.columns.str.strip()
for kol in data.select_dtypes(exclude="number").columns:
    data[kol] = data[kol].str.strip()

data = data.drop(columns=["loan_id"])
data["education"] = (data["education"] == "Graduate").astype(int)
data["self_employed"] = (data["self_employed"] == "Yes").astype(int)
data["loan_status"] = (data["loan_status"] == "Approved").astype(int)

# --- Pemeriksaan missing value per kolom (bukti untuk Bab III) ---
missing = data.isnull().sum()
print("Pemeriksaan missing value per kolom:")
if missing.sum() == 0:
    print("  Tidak ada missing value (0 pada seluruh", len(data.columns), "kolom)")
else:
    print(missing[missing > 0].to_string())

print("\nJumlah data :", data.shape[0], "baris x", data.shape[1], "kolom")
print("Mata uang   : Rupee (INR), tanpa konversi")
print(data["loan_status"].value_counts().rename({1: "Disetujui", 0: "Ditolak"}).to_string())
data.head()

KOLOM_ASET = ["residential_assets_value", "commercial_assets_value",
              "luxury_assets_value", "bank_asset_value"]


def tambah_fitur(df):
    """Membentuk 3 fitur turunan. Dipakai saat melatih model maupun saat memprediksi,
    supaya perhitungannya selalu konsisten."""
    df = df.copy()
    df["total_aset"] = df[KOLOM_ASET].sum(axis=1)
    df["rasio_pinjaman_penghasilan"] = df["loan_amount"] / df["income_annum"].replace(0, np.nan)
    df["rasio_cakupan_aset"] = df["total_aset"] / df["loan_amount"].replace(0, np.nan)
    # penghasilan atau pinjaman bernilai 0 -> rasio diisi 0 agar tidak menghasilkan inf/NaN
    df["rasio_pinjaman_penghasilan"] = df["rasio_pinjaman_penghasilan"].fillna(0)
    df["rasio_cakupan_aset"] = df["rasio_cakupan_aset"].fillna(0)
    return df


data = tambah_fitur(data)

print("Jumlah fitur sekarang:", data.shape[1] - 1, "(sebelumnya 11)")
data[["loan_amount", "income_annum", "total_aset",
      "rasio_pinjaman_penghasilan", "rasio_cakupan_aset"]].head()

FITUR_TURUNAN = ["total_aset", "rasio_pinjaman_penghasilan", "rasio_cakupan_aset"]

TARGET = "loan_status"
X = data.drop(columns=[TARGET])
y = data[TARGET]
FITUR = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred_test = model.predict(X_test)
METRIK = {
    "Akurasi": accuracy_score(y_test, pred_test),
    "Precision": precision_score(y_test, pred_test),
    "Recall": recall_score(y_test, pred_test),
    "F1-Score": f1_score(y_test, pred_test),
}
LAPORAN = classification_report(y_test, pred_test, target_names=["Rejected", "Approved"])
for k, v in METRIK.items():
    print(f"{k:10s}: {v:.2%}")
print()
print(LAPORAN)

# --- Angka mentah confusion matrix ---
cm_val = confusion_matrix(y_test, pred_test)
TN, FP, FN, TP = cm_val.ravel()
n_uji = len(y_test)

print("Confusion matrix data uji:")
print(f"  True Negative  (ditolak, benar)   : {TN}")
print(f"  False Positive (ditolak, dikira disetujui) : {FP}")
print(f"  False Negative (disetujui, dikira ditolak) : {FN}")
print(f"  True Positive  (disetujui, benar) : {TP}")
print(f"  Total data uji : {n_uji}\n")

# --- Perhitungan manual ---
persetujuan_manual = (data[TARGET] == 1).sum() / len(data)
akurasi_manual = (TP + TN) / n_uji
presisi_manual = TP / (TP + FP)
recall_manual = TP / (TP + FN)

# --- Satu prediksi dihitung ulang dari 100 pohon ---
baris_uji = X_test.iloc[[0]]
prob_pustaka = model.predict_proba(baris_uji)[0][1]
prob_manual = np.mean([pohon.predict_proba(baris_uji.values)[0][1]
                       for pohon in model.estimators_])

validasi = pd.DataFrame([
    ("Tingkat persetujuan (seluruh data)", persetujuan_manual, data[TARGET].mean()),
    ("Akurasi = (TP+TN)/total", akurasi_manual, METRIK["Akurasi"]),
    ("Precision = TP/(TP+FP)", presisi_manual, METRIK["Precision"]),
    ("Recall = TP/(TP+FN)", recall_manual, METRIK["Recall"]),
    ("Peluang 1 pengajuan (rata-rata 100 pohon)", prob_manual, prob_pustaka),
], columns=["Besaran", "Hitung manual", "Hasil pustaka"])
validasi["Selisih"] = (validasi["Hitung manual"] - validasi["Hasil pustaka"]).abs()

print("Tabel validasi perhitungan:")
print(validasi.to_string(index=False,
                         formatters={"Hitung manual": "{:.6f}".format,
                                     "Hasil pustaka": "{:.6f}".format,
                                     "Selisih": "{:.2e}".format}))

if validasi["Selisih"].max() < 1e-9:
    print("\nSeluruh selisih = 0. Perhitungan dashboard terverifikasi.")
else:
    print("\nPERIKSA KEMBALI: ada selisih yang tidak nol.")

NAMA_FITUR = {
    "no_of_dependents": "Jumlah tanggungan",
    "education": "Pendidikan",
    "self_employed": "Wiraswasta",
    "income_annum": "Penghasilan per tahun",
    "loan_amount": "Jumlah pinjaman",
    "loan_term": "Tenor (tahun)",
    "cibil_score": "Skor kredit (CIBIL)",
    "residential_assets_value": "Aset rumah tinggal",
    "commercial_assets_value": "Aset komersial",
    "luxury_assets_value": "Aset mewah",
    "bank_asset_value": "Aset di bank",
    "total_aset": "Total aset",
    "rasio_pinjaman_penghasilan": "Rasio pinjaman / penghasilan",
    "rasio_cakupan_aset": "Rasio cakupan aset",
}
HIJAU, MERAH, BIRU, NAVY = "#10b981", "#ef4444", "#3b82f6", "#0f172a"
WARNA_STATUS = {"Disetujui": HIJAU, "Ditolak": MERAH}


def rupee(x):
    """Nilai Rupee dengan pemisah ribuan gaya Indonesia, contoh: 15.000.000 Rupee"""
    return f"₹{x:,.0f}".replace(",", ".")


def singkat(x):
    """Format ringkas: mata uang tetap Rupee, satuan besar memakai kata Indonesia."""
    if abs(x) >= 1e6:
        return f"₹{x/1e6:.1f} juta".replace(".", ",")
    if abs(x) >= 1e3:
        return f"₹{x/1e3:.0f} ribu"
    return f"₹{x:,.0f}"


def gaya(fig, tinggi=360):
    fig.update_layout(template="plotly_white", height=tinggi,
                      margin=dict(l=20, r=20, t=50, b=20),
                      font=dict(family="Poppins, sans-serif", size=13, color=NAVY),
                      title_font=dict(size=16), legend_title_text="")
    return fig


data_tampil = data.assign(Status=data[TARGET].map({1: "Disetujui", 0: "Ditolak"}))

CSS = """
.hero {background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #0d9488 100%);
         border-radius: 18px; padding: 28px 32px; color: white !important;}
.hero h1 {margin: 0; font-size: 30px; color: white !important;}
.hero p {margin: 6px 0 0; opacity: .85; font-size: 15px; color: white !important;}
.badge {display:inline-block; background: rgba(255,255,255,.15); padding: 4px 12px;
        border-radius: 999px; font-size: 12px; margin-top: 12px; margin-right: 6px; color: white !important;}
.kpi-row {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;}
.kpi {background: white; border-radius: 14px; padding: 16px 20px; border: 1px solid #e2e8f0;
      box-shadow: 0 2px 8px rgba(15,23,42,.06);}
.kpi .label {font-size: 13px; color: #64748b !important;}
.kpi .value {font-size: 26px; font-weight: 700; color: #0f172a !important; margin-top: 4px;}
.kpi .sub {font-size: 12px; color: #94a3b8 !important;}
.hasil {border-radius: 16px; padding: 22px 24px; color: white !important;}
.hasil h2 {margin: 0 0 4px; font-size: 26px; color: white !important;}
.hasil p, .hasil li, .hasil b {color: white !important; margin: 4px 0; font-size: 14px;}
.catatan {background: #f8fafc; border-left: 4px solid #3b82f6; border-radius: 10px;
          padding: 14px 18px; margin-top: 12px; color: #0f172a !important;}
.catatan li, .catatan b {color: #0f172a !important;}
.catatan table {width:100%; border-collapse:collapse;}
.catatan th, .catatan td, .catatan table {color:#0f172a !important; background:transparent !important;}
.catatan th {border-bottom:1px solid #cbd5e1; font-weight:600;}
.catatan tbody tr:nth-child(even) td, .catatan tr:nth-child(even) td {background:#eef2f7 !important;}
footer {display: none !important;}
"""

THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="teal", neutral_hue="slate",
                       font=gr.themes.GoogleFont("Poppins"))

# ---------- Komponen HTML ----------
def html_header():
    jumlah = f"{len(data):,}".replace(",", ".")
    return f"""
    <div class="hero">
      <h1>💳 Dashboard Prediksi Persetujuan Pinjaman</h1>
      <p>Alat bantu analis kredit untuk menilai kelayakan pengajuan pinjaman secara otomatis.</p>
      <p style="font-size:13px">Sumber data: dataset publik India. Nilai uang ditampilkan dalam
         <b>Rupee (₹)</b> tanpa konversi, karena konversi nominal tidak menyesuaikan daya beli
         dan dapat disalahartikan sebagai gambaran pasar kredit Indonesia.</p>
      <span class="badge">🌲 Random Forest</span>
      <span class="badge">📊 {jumlah} data pengajuan</span>
      <span class="badge">₹ Satuan Rupee (data asli)</span>
    </div>"""


def html_kpi():
    kartu = [
        ("Total Pengajuan", f"{len(data):,}".replace(",", "."), "dataset Kaggle"),
        ("Tingkat Persetujuan", f"{data[TARGET].mean():.1%}", "pengajuan disetujui"),
        ("Akurasi Model", f"{METRIK['Akurasi']:.1%}", "pada 20% data uji"),
        ("Rata-rata Pinjaman", singkat(data['loan_amount'].mean()), "per pengajuan"),
    ]
    isi = "".join(f'<div class="kpi"><div class="label">{l}</div>'
                  f'<div class="value">{v}</div><div class="sub">{s}</div></div>'
                  for l, v, s in kartu)
    return f'<div class="kpi-row">{isi}</div>'


# ---------- Grafik eksplorasi ----------
def grafik_status():
    v = data_tampil["Status"].value_counts().reset_index()
    fig = px.pie(v, names="Status", values="count", hole=.6, color="Status",
                 color_discrete_map=WARNA_STATUS, title="Proporsi Status Pinjaman")
    fig.update_traces(textinfo="percent+label", textfont_size=14)
    fig.update_layout(showlegend=False)
    return gaya(fig)


def grafik_cibil():
    fig = px.histogram(data_tampil, x="cibil_score", color="Status", nbins=40,
                       color_discrete_map=WARNA_STATUS, opacity=.9, barmode="stack",
                       title="Skor Kredit vs Status Pinjaman",
                       labels={"cibil_score": "Skor kredit (CIBIL)"})
    fig.update_layout(yaxis_title="Jumlah pengajuan")
    fig.add_vline(x=550, line_dash="dash", line_color=NAVY,
                  annotation_text="± batas 550", annotation_position="top")
    return gaya(fig)


def grafik_pinjaman():
    fig = px.box(data_tampil.assign(juta=data_tampil["loan_amount"] / 1e6),
                 x="Status", y="juta", color="Status", color_discrete_map=WARNA_STATUS,
                 title="Jumlah Pinjaman per Status",
                 labels={"juta": "Jumlah pinjaman (₹ juta)", "Status": ""})
    fig.update_layout(showlegend=False)
    return gaya(fig)


def grafik_tenor():
    t = data_tampil.groupby("loan_term")[TARGET].mean().reset_index()
    fig = px.bar(t, x="loan_term", y=TARGET, title="Tingkat Persetujuan per Tenor",
                 labels={"loan_term": "Tenor (tahun)", TARGET: "Tingkat persetujuan"},
                 color=TARGET, color_continuous_scale=["#ef4444", "#facc15", "#10b981"])
    fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%")
    return gaya(fig)


def grafik_rasio():
    fig = px.box(data_tampil[data_tampil["rasio_pinjaman_penghasilan"] < 10],
                 x="Status", y="rasio_pinjaman_penghasilan", color="Status",
                 color_discrete_map=WARNA_STATUS,
                 title="Rasio Pinjaman / Penghasilan per Status",
                 labels={"rasio_pinjaman_penghasilan": "Pinjaman ÷ penghasilan tahunan (kali)",
                         "Status": ""})
    fig.update_layout(showlegend=False)
    return gaya(fig)


# ---------- Prediksi ----------
def gauge(p):
    warna = HIJAU if p >= .5 else MERAH
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number={"suffix": "%", "font": {"size": 44, "color": warna}},
        title={"text": "Peluang Disetujui", "font": {"size": 16}},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": warna, "thickness": .3},
               "steps": [{"range": [0, 50], "color": "#fee2e2"},
                         {"range": [50, 100], "color": "#d1fae5"}],
               "threshold": {"line": {"color": NAVY, "width": 3}, "value": 50}}))
    return gaya(fig, 300)


def catatan_analis(cibil, income, loan_amount, total_aset):
    c = []
    if cibil >= 750:
        c.append("🟢 Skor kredit <b>sangat baik</b>")
    elif cibil >= 550:
        c.append("🟡 Skor kredit <b>cukup</b>")
    else:
        c.append("🔴 Skor kredit <b>rendah</b> — faktor penolakan utama")
    rasio = loan_amount / income if income else 0
    c.append(("🟢" if rasio <= 3 else "🟡" if rasio <= 4 else "🔴") +
             f" Pinjaman <b>{rasio:.1f}×</b> penghasilan tahunan")
    cover = total_aset / loan_amount if loan_amount else 0
    c.append(("🟢" if cover >= 1.5 else "🟡" if cover >= 1 else "🔴") +
             f" Total aset menutupi <b>{cover:.1f}×</b> nilai pinjaman")
    return c


def prediksi_satu(dependents, education, self_employed, income, loan_amount, loan_term,
                  cibil, res_asset, com_asset, lux_asset, bank_asset):
    baris = pd.DataFrame([{
        "no_of_dependents": dependents, "education": education, "self_employed": self_employed,
        "income_annum": income, "loan_amount": loan_amount, "loan_term": loan_term,
        "cibil_score": cibil, "residential_assets_value": res_asset,
        "commercial_assets_value": com_asset, "luxury_assets_value": lux_asset,
        "bank_asset_value": bank_asset,
    }])
    baris = tambah_fitur(baris)[FITUR].astype(float)
    p = model.predict_proba(baris)[0][1]

    setuju = p >= .5
    warna = "linear-gradient(120deg,#059669,#10b981)" if setuju else "linear-gradient(120deg,#b91c1c,#ef4444)"
    judul = "✅ PINJAMAN DISETUJUI" if setuju else "❌ PINJAMAN DITOLAK"
    hasil = (f'<div class="hasil" style="background:{warna}">'
             f'<h2>{judul}</h2>'
             f'<p>Pengajuan <b>{rupee(loan_amount)}</b> selama <b>{loan_term} tahun</b></p>'
             f'<p>Penghasilan <b>{rupee(income)}</b>/tahun · Skor kredit <b>{cibil}</b></p></div>')

    total_aset = res_asset + com_asset + lux_asset + bank_asset
    poin = "".join(f"<li>{c}</li>" for c in catatan_analis(cibil, income, loan_amount, total_aset))
    hasil += (f'<div class="catatan"><b>Catatan analis</b> '
              f'<span style="color:#64748b;font-size:12px">(ambang batas aturan umum; '
              f'rasionya sendiri juga dipakai sebagai fitur model)</span>'
              f'<ul style="margin:8px 0 0;padding-left:18px">{poin}</ul></div>')
    return hasil, gauge(p)


def contoh_profil(jenis):
    if jenis == "baik":
        return 1, 1, 0, 8_000_000, 16_000_000, 6, 820, 11_000_000, 8_000_000, 19_000_000, 6_500_000
    return 4, 0, 1, 3_200_000, 19_000_000, 18, 420, 1_600_000, 500_000, 4_300_000, 800_000


# ---------- Prediksi CSV ----------
KOLOM_DASAR = [k for k in FITUR if k not in FITUR_TURUNAN]


def prediksi_banyak(file):
    if file is None:
        raise gr.Error("Silakan upload file CSV terlebih dahulu.")
    path = file if isinstance(file, str) else file.name
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    for kol in df.select_dtypes(exclude="number").columns:
        df[kol] = df[kol].str.strip()
    if "education" in df.columns and not pd.api.types.is_numeric_dtype(df["education"]):
        df["education"] = (df["education"] == "Graduate").astype(int)
    if "self_employed" in df.columns and not pd.api.types.is_numeric_dtype(df["self_employed"]):
        df["self_employed"] = (df["self_employed"] == "Yes").astype(int)

    kurang = [c for c in KOLOM_DASAR if c not in df.columns]
    if kurang:
        raise gr.Error(f"Kolom berikut tidak ada di CSV: {', '.join(kurang)}")

    # --- Penanganan missing value ---
    n_awal = len(df)
    df = df.dropna(subset=KOLOM_DASAR).reset_index(drop=True)
    n_dibuang = n_awal - len(df)
    if df.empty:
        raise gr.Error("Semua baris mengandung sel kosong pada kolom yang dibutuhkan, "
                       "sehingga tidak ada yang bisa diprediksi.")

    df = tambah_fitur(df)
    hasil = df.copy()
    hasil["peluang_disetujui"] = model.predict_proba(df[FITUR])[:, 1].round(4)
    hasil["prediksi"] = np.where(model.predict(df[FITUR]) == 1, "Disetujui", "Ditolak")
    hasil.to_csv("hasil_prediksi.csv", index=False)

    tampil = hasil[["prediksi", "peluang_disetujui", "cibil_score",
                    "income_annum", "loan_amount", "loan_term"]].copy()
    tampil["peluang_disetujui"] = (tampil["peluang_disetujui"] * 100).round(1).astype(str) + "%"
    tampil["income_annum"] = tampil["income_annum"].map(rupee)
    tampil["loan_amount"] = tampil["loan_amount"].map(rupee)
    tampil.columns = ["Prediksi", "Peluang disetujui", "Skor kredit",
                      "Penghasilan/tahun", "Jumlah pinjaman", "Tenor (thn)"]

    n_ok = int((hasil["prediksi"] == "Disetujui").sum())
    n_total = f"{len(hasil):,}".replace(",", ".")
    kartu = [f'<div class="kpi"><div class="label">Diproses</div><div class="value">{n_total}</div></div>',
             f'<div class="kpi"><div class="label">Disetujui</div>'
             f'<div class="value" style="color:{HIJAU} !important">{n_ok}</div></div>',
             f'<div class="kpi"><div class="label">Ditolak</div>'
             f'<div class="value" style="color:{MERAH} !important">{len(hasil)-n_ok}</div></div>']
    if n_dibuang:
        kartu.append(f'<div class="kpi"><div class="label">Baris dilewati</div>'
                     f'<div class="value">{n_dibuang}</div>'
                     f'<div class="sub">ada sel kosong</div></div>')
    kolom = len(kartu)
    ringkas = (f'<div class="kpi-row" style="grid-template-columns:repeat({kolom},1fr)">'
               + "".join(kartu) + '</div>')

    fig = px.histogram(hasil, x="peluang_disetujui", color="prediksi", nbins=20,
                       color_discrete_map=WARNA_STATUS, title="Sebaran Peluang Disetujui",
                       labels={"peluang_disetujui": "Peluang disetujui", "prediksi": ""})
    fig.update_layout(yaxis_title="Jumlah pengajuan")
    return ringkas, gaya(fig, 320), tampil, "hasil_prediksi.csv"


# ---------- Evaluasi ----------
def html_metrik():
    ket = {"Akurasi": "prediksi yang benar",
           "Precision": "yang diprediksi disetujui, benar disetujui",
           "Recall": "yang seharusnya disetujui, berhasil ditangkap",
           "F1-Score": "keseimbangan precision & recall"}
    isi = "".join(f'<div class="kpi"><div class="label">{k}</div><div class="value">{v:.1%}</div>'
                  f'<div class="sub">{ket[k]}</div></div>' for k, v in METRIK.items())
    return f'<div class="kpi-row">{isi}</div>'


def grafik_confusion():
    cm = confusion_matrix(y_test, pred_test)
    label = ["Ditolak", "Disetujui"]
    fig = px.imshow(cm, x=label, y=label, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Prediksi model", y="Status sebenarnya", color="Jumlah"),
                    title="Confusion Matrix (data uji)")
    fig.update_traces(textfont_size=22)
    fig.update_layout(coloraxis_showscale=False)
    return gaya(fig, 380)


def grafik_importance():
    imp = (pd.Series(model.feature_importances_, index=[NAMA_FITUR[f] for f in FITUR])
           .sort_values().reset_index())
    imp.columns = ["Fitur", "Importance"]
    fig = px.bar(imp, x="Importance", y="Fitur", orientation="h", text_auto=".1%",
                 color="Importance", color_continuous_scale=["#bfdbfe", "#1e3a8a"],
                 title="Faktor Penentu Keputusan (Feature Importance)")
    fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", yaxis_title="")
    return gaya(fig, 480)


def html_validasi():
    baris = "".join(
        f"<tr><td style='padding:6px 10px'>{nama}</td>"
        f"<td style='padding:6px 10px;text-align:right'>{man:.6f}</td>"
        f"<td style='padding:6px 10px;text-align:right'>{pus:.6f}</td>"
        f"<td style='padding:6px 10px;text-align:right'>{sel:.0e}</td></tr>"
        for nama, man, pus, sel in validasi.itertuples(index=False, name=None))
    return ('<div class="catatan"><b>Validasi perhitungan</b>'
            '<table style="width:100%;border-collapse:collapse;margin-top:8px;font-size:13px">'
            '<tr><th style="text-align:left;padding:6px 10px">Besaran</th>'
            '<th style="text-align:right;padding:6px 10px">Hitung manual</th>'
            '<th style="text-align:right;padding:6px 10px">Hasil pustaka</th>'
            '<th style="text-align:right;padding:6px 10px">Selisih</th></tr>'
            f'{baris}</table></div>')

GR6 = int(gr.__version__.split(".")[0]) >= 6
gaya_blocks = {} if GR6 else {"theme": THEME, "css": CSS}
gaya_launch = {"theme": THEME, "css": CSS} if GR6 else {}

with gr.Blocks(title="Loan Approval Dashboard", **gaya_blocks) as demo:
    gr.HTML(html_header())
    gr.HTML(html_kpi())

    # ---------- Tab 1 ----------
    with gr.Tab("📊 Ringkasan Data"):
        gr.Markdown(
            "Gambaran data pengajuan pinjaman. Skor **CIBIL** adalah skor biro kredit India, "
            "fungsinya analog dengan **SLIK OJK** di Indonesia meski skalanya berbeda. "
            "Seluruh nilai uang dalam **Rupee (₹)** sesuai data aslinya.")
        with gr.Row():
            gr.Plot(grafik_status(), show_label=False)
            gr.Plot(grafik_cibil(), show_label=False)
        with gr.Row():
            gr.Plot(grafik_pinjaman(), show_label=False)
            gr.Plot(grafik_tenor(), show_label=False)
        gr.Plot(grafik_rasio(), show_label=False)

    # ---------- Tab 2 ----------
    with gr.Tab("📝 Cek Kelayakan Pinjaman"):
        with gr.Row():
            btn_baik = gr.Button("👍 Isi contoh profil baik", size="sm")
            btn_buruk = gr.Button("👎 Isi contoh profil berisiko", size="sm")
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                with gr.Group():
                    gr.Markdown("#### 👤 Profil pemohon")
                    with gr.Row():
                        education = gr.Radio([("Bukan Sarjana", 0), ("Sarjana", 1)], value=1, label="Pendidikan")
                        self_employed = gr.Radio([("Karyawan", 0), ("Wiraswasta", 1)], value=0, label="Pekerjaan")
                    dependents = gr.Slider(0, 5, value=2, step=1, label="Jumlah tanggungan")
                    income = gr.Number(value=5_000_000, precision=0, label="Penghasilan per tahun (₹)")
                    cibil = gr.Slider(300, 900, value=650, step=1, label="Skor kredit CIBIL (300–900)")
                with gr.Group():
                    gr.Markdown("#### 💰 Pinjaman yang diajukan")
                    with gr.Row():
                        loan_amount = gr.Number(value=15_000_000, precision=0, label="Jumlah pinjaman (₹)")
                        loan_term = gr.Slider(2, 20, value=10, step=2, label="Tenor (tahun)")
                with gr.Group():
                    gr.Markdown("#### 🏠 Aset / jaminan (₹)")
                    with gr.Row():
                        res_asset = gr.Number(value=7_000_000, precision=0, label="Rumah tinggal")
                        com_asset = gr.Number(value=5_000_000, precision=0, label="Komersial")
                    with gr.Row():
                        lux_asset = gr.Number(value=15_000_000, precision=0, label="Barang mewah")
                        bank_asset = gr.Number(value=5_000_000, precision=0, label="Simpanan di bank")
                tombol = gr.Button("🔍 Cek Kelayakan", variant="primary", size="lg")
            with gr.Column(scale=2):
                hasil_html = gr.HTML('<div class="catatan">Isi data pemohon lalu klik <b>Cek Kelayakan</b>.</div>')
                hasil_gauge = gr.Plot(show_label=False)

        input_semua = [dependents, education, self_employed, income, loan_amount, loan_term,
                       cibil, res_asset, com_asset, lux_asset, bank_asset]
        tombol.click(prediksi_satu, inputs=input_semua, outputs=[hasil_html, hasil_gauge])
        btn_baik.click(lambda: contoh_profil("baik"), outputs=input_semua).then(
            prediksi_satu, inputs=input_semua, outputs=[hasil_html, hasil_gauge])
        btn_buruk.click(lambda: contoh_profil("buruk"), outputs=input_semua).then(
            prediksi_satu, inputs=input_semua, outputs=[hasil_html, hasil_gauge])

    # ---------- Tab 3 ----------
    with gr.Tab("📂 Prediksi Massal (CSV)"):
        gr.Markdown(
            "Upload banyak pengajuan sekaligus. Kolom CSV sama seperti dataset dan nilainya tetap "
            "dalam **Rupee**, sehingga file asli Kaggle bisa langsung dipakai tanpa pengaturan apa pun. "
            "Baris yang memiliki sel kosong otomatis dilewati dan jumlahnya dilaporkan.")
        with gr.Row():
            file_in = gr.File(label="Upload CSV", file_types=[".csv"])
            tombol_batch = gr.Button("⚡ Prediksi Semua", variant="primary")
        ringkas_out = gr.HTML()
        grafik_batch = gr.Plot(show_label=False)
        tabel_out = gr.Dataframe(label="Hasil prediksi", max_height=400)
        file_out = gr.File(label="⬇️ Unduh hasil (CSV)")
        tombol_batch.click(prediksi_banyak, inputs=[file_in],
                           outputs=[ringkas_out, grafik_batch, tabel_out, file_out])

    # ---------- Tab 4 ----------
    with gr.Tab("🎯 Evaluasi Model"):
        gr.Markdown("Kinerja **Random Forest** pada **20% data uji** (data yang tidak dipakai saat melatih model).")
        gr.HTML(html_metrik())
        with gr.Row():
            gr.Plot(grafik_confusion(), show_label=False)
            gr.Plot(grafik_importance(), show_label=False)
        gr.HTML(html_validasi())
        with gr.Accordion("📄 Classification report lengkap", open=False):
            gr.Markdown(f"```\n{LAPORAN}\n```")

if __name__ == "__main__":
    demo.launch(**gaya_launch)
