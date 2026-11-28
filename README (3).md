# 📈 Telco Churn Analytics: Prediksi & Segmentasi Pelanggan

> Dashboard machine learning untuk **memprediksi pelanggan yang akan berhenti berlangganan (churn)** dan **mengelompokkan pelanggan (clustering)** pada perusahaan telekomunikasi, agar pendapatan tetap terjaga.

![Streamlit](https://img.shields.io/badge/Streamlit-D9506A?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-EF8274?style=flat-square&logo=scikitlearn&logoColor=white)
![kmodes](https://img.shields.io/badge/kmodes-F2A45F?style=flat-square)
![Plotly](https://img.shields.io/badge/Plotly-F4A6BE?style=flat-square&logo=plotly&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-962D3E?style=flat-square&logo=python&logoColor=white)

🔗 **Demo aplikasi:** `<link Streamlit Cloud di sini>`

---

## 💡 Latar Belakang

Setiap pelanggan yang berhenti berlangganan (*churn*) berarti **pendapatan bulanan yang hilang**. Mendapatkan pelanggan baru juga jauh lebih mahal daripada mempertahankan pelanggan lama. Karena itu, perusahaan perlu tahu **siapa yang berisiko churn** dan **kelompok pelanggan mana yang perlu diprioritaskan**.

Proyek ini menjawab kebutuhan tersebut dengan:
1. **Prediksi (klasifikasi)**: memperkirakan peluang churn setiap pelanggan.
2. **Clustering (segmentasi)**: mengelompokkan pelanggan yang profilnya mirip untuk strategi promo yang tepat sasaran.

---

## 🧭 Menu Dashboard

| Menu | Isi |
|---|---|
| 🏠 **Beranda** | Kartu KPI (total pelanggan, pelanggan churn, rata-rata tenure, pendapatan hilang), tingkat retensi, churn rate per lama berlangganan, pelanggan per jenis internet, fokus utama bisnis |
| 🔎 **Eksplorasi Data** | Sunburst Kontrak → Internet, heatmap Kontrak × Metode Pembayaran, 3 segmen dengan risiko churn tertinggi, kurva retensi, churn rate per atribut, sebaran tagihan bulanan |
| 🔮 **Prediksi Pelanggan** | Form data 1 pelanggan → hasil prediksi (churn / bertahan), peluang churn, tingkat risiko, kekuatan loyalitas, **tabel hasil dari setiap model** (lengkap dengan info apakah ketiga model sepakat), **simulasi "bagaimana jika"** (ganti kontrak & lama berlangganan), rekomendasi retensi, unduh hasil |
| 📂 **Prediksi Massal** | Upload CSV atau ambil 300 data acak → ringkasan, pendapatan berisiko, treemap risiko, distribusi peluang churn, **10 pelanggan dengan risiko tertinggi**, akurasi otomatis jika ada label, unduh hasil |
| 📊 **Evaluasi Model** | 6 metrik (Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC) + penjelasannya, target kualitas model, Cumulative Gains, Precision–Recall curve, confusion matrix, pengaruh ambang batas, **perbandingan 3 model klasifikasi** (heatmap skor + PR curve 3 model + model terbaik per metrik), hasil cross-validation dari notebook |
| 💡 **Insight & Rekomendasi** | Faktor yang paling memengaruhi churn (koefisien untuk Logistic Regression, *feature importance* untuk Random Forest & Gradient Boosting), temuan dari data, tabel rekomendasi bisnis berprioritas |
| 🧩 **Clustering** | **K-Means, K-Medoids, K-Modes, K-Prototypes**: ringkasan tiap cluster, peta PCA 2D, churn rate per cluster, radar profil, komposisi atribut, profil cluster, medoid/modus, metode Elbow, perbandingan 4 algoritma, panduan singkat, unduh hasil |

⚙️ **Pengaturan Prediksi** (sidebar):
- 🤖 **Algoritma klasifikasi**: pilih Logistic Regression, Random Forest, atau Gradient Boosting. Pilihan ini dipakai di menu Prediksi Pelanggan, Prediksi Massal, Evaluasi Model, dan Insight.
- 🎚️ **Ambang batas prediksi churn** menentukan kapan pelanggan dianggap churn. Turunkan untuk mendeteksi lebih banyak pelanggan berisiko (recall naik), dan naikkan untuk mengurangi salah alarm (precision naik).

### 🎨 Tampilan
- Tema **ekonomi × telekomunikasi** dengan warna soft **merah · oranye · pink**.
- Latar terang (krem) dengan **teks gelap** supaya kontras dan mudah dibaca.
- Ilustrasi grafik naik, tumpukan koin, dan menara sinyal dengan gelombang beranimasi.
- Font **Plus Jakarta Sans**.

---

## 🧠 Model Prediksi

Tersedia **3 algoritma klasifikasi** yang bisa dipilih di sidebar:

| Model | Pengaturan | Keterangan |
|---|---|---|
| **Logistic Regression** ⭐ | `C=10`, `class_weight="balanced"`, `max_iter=1000` | model terbaik di notebook (hasil GridSearchCV) |
| **Random Forest** | `n_estimators=200`, `class_weight="balanced"` | gabungan banyak pohon keputusan |
| **Gradient Boosting** | default scikit-learn | pohon keputusan bertahap |

Semua model memakai pipeline preprocessing yang sama:

| Komponen | Detail |
|---|---|
| Fitur numerik (4) | `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges` → imputasi median → StandardScaler |
| Fitur kategorikal (15) | demografi, layanan, kontrak, pembayaran → imputasi modus → One-Hot Encoding |
| Pembagian data | 80% train / 20% test, stratified, `random_state=42` |
| Validasi | Stratified 5-Fold Cross-Validation |
| Tuning | GridSearchCV untuk `C` ∈ {0.01, 0.1, 1, 10} |

### Hasil dari Notebook

| Model | CV Accuracy | CV F1-score | CV ROC-AUC |
|---|---|---|---|
| Gradient Boosting | 0.8033 | 0.5902 | 0.8478 |
| **Logistic Regression** ⭐ | 0.7488 | **0.6286** | 0.8459 |
| Random Forest | 0.7888 | 0.5439 | 0.8247 |

**Data uji (Logistic Regression):** Accuracy **0.7402** · F1-score **0.6155** · ROC-AUC **0.8406** · Recall churn **0.78**

> Data tidak seimbang (±27% churn), sehingga **F1-score** dan **ROC-AUC** lebih penting daripada accuracy. Logistic Regression dipilih karena F1-score-nya tertinggi, mudah dijelaskan, dan ringan.

---

## 🧩 Clustering

Clustering bersifat *unsupervised*: kolom `Churn` **tidak dipakai** untuk membentuk cluster, dan baru dipakai setelahnya untuk melihat risiko tiap cluster.

| Algoritma | Jenis data | Pusat cluster | Cara mengukur jarak | Implementasi |
|---|---|---|---|---|
| **K-Means** | numerik (+ one-hot) | rata-rata (centroid) | Euclidean | `sklearn.cluster.KMeans` |
| **K-Medoids** | numerik (+ one-hot) | pelanggan asli (medoid) | Euclidean | NumPy (alternating + init k-medoids++) |
| **K-Modes** | kategorikal (tenure & tagihan diubah jadi kategori) | modus | jumlah atribut yang berbeda | `kmodes.KModes` (init Huang) |
| **K-Prototypes** | campuran | centroid + modus | Euclidean + γ × jumlah atribut berbeda | `kmodes.KPrototypes` (init Cao) |

**Pengaturan:** algoritma, jumlah cluster `k` (2–8), atribut kategorikal, jumlah sampel (K-Medoids maks. 3.000), dan seed.

**Evaluasi:**
- **Silhouette score** (−1 sampai 1): makin tinggi, makin jelas pemisahan antar cluster. Dihitung di ruang yang sama untuk semua algoritma agar adil dibandingkan.
- **Cost**: fungsi objektif masing-masing algoritma (makin kecil makin rapat).
- **Metode Elbow**: cost & silhouette untuk k = 2–8.
- **Perbandingan 4 algoritma**: silhouette, selisih churn antar cluster, ukuran cluster terkecil, waktu proses.

> K-Medoids ditulis sendiri dengan NumPy karena library `scikit-learn-extra` belum menyediakan versi siap pakai untuk Python terbaru dan sering gagal di-install di Streamlit Cloud.

---

## 🔍 Temuan Utama

1. 📝 Pelanggan **kontrak bulanan** paling sering churn.
2. ⏳ **Pelanggan baru** (tenure pendek) paling rentan berhenti.
3. 🌐 Pengguna **Fiber optic** lebih sering churn dibanding DSL.
4. 💳 Pembayar **Electronic check** memiliki churn tertinggi.
5. 🧰 **Tech Support** & **Online Security** membantu mempertahankan pelanggan.

### Rekomendasi Bisnis
- Diskon untuk pindah dari kontrak bulanan ke kontrak 1–2 tahun
- Program onboarding & loyalitas di 6–12 bulan pertama
- Bundling Tech Support + Online Security
- Cashback untuk beralih ke pembayaran otomatis
- Evaluasi kualitas & harga paket fiber optic
- Gunakan Prediksi Massal & Clustering untuk menentukan target promo

---

## 📁 Struktur Repository

```
telco-churn-analytics/
├── app.py                                 ← kode dashboard
├── requirements.txt                       ← daftar library
├── README.md                              ← dokumentasi
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   ← dataset (wajib)
├── telco_churn_model.pkl                  ← model tersimpan (opsional)
└── .streamlit/
    └── config.toml                        ← warna tema
```

Jika `telco_churn_model.pkl` ada dan bisa dimuat, file itu dipakai sebagai Logistic Regression. Model lainnya (dan Logistic Regression bila `.pkl` tidak ada) otomatis dilatih dari CSV saat aplikasi pertama kali dibuka, lalu disimpan di cache.

---

## 🚀 Menjalankan di Lokal

```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501` di browser.

## ☁️ Deploy ke Streamlit Community Cloud

1. Push semua file (termasuk folder `.streamlit/` dan dataset CSV) ke GitHub.
2. Masuk ke [share.streamlit.io](https://share.streamlit.io) dengan akun GitHub.
3. Klik **Create app** → pilih repo, branch `main`, main file `app.py`.
4. Klik **Deploy** dan tunggu instalasi selesai.

---

## 📤 Format CSV untuk Prediksi Massal

Wajib memiliki 19 kolom berikut (nama harus sama persis):

```
SeniorCitizen, tenure, MonthlyCharges, TotalCharges, gender, Partner, Dependents,
PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup,
DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract,
PaperlessBilling, PaymentMethod
```

Kolom `customerID` dan `Churn` boleh ada. Jika `Churn` (Yes/No) tersedia, akurasi prediksi dihitung otomatis.

---

## 🛠️ Troubleshooting

| Masalah | Solusi |
|---|---|
| Muncul "Model belum bisa disiapkan" | Pastikan dataset CSV ada di folder yang sama dengan `app.py` |
| `ModuleNotFoundError` | Jalankan `pip install -r requirements.txt` |
| Warna tema tidak berubah | Pastikan nama folder `.streamlit` (diawali titik) dan sejajar dengan `app.py` |
| Gagal upload CSV | Cocokkan nama kolom dengan format di atas |
| Menu Clustering terasa lambat | K-Prototypes & tombol Elbow paling berat, jadi kecilkan jumlah sampel. Hasil yang sama disimpan di cache |

---

## 📦 Sumber & Teknologi

- Dataset: [Telco Customer Churn, Kaggle (blastchar)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7.043 pelanggan, 21 kolom
- Python · Streamlit · scikit-learn · kmodes · pandas · NumPy · Plotly · joblib
