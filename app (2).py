"""
Telco Churn Analytics — Prediksi & Segmentasi Pelanggan
-------------------------------------------------------
Dashboard Streamlit bertema ekonomi × telekomunikasi (soft merah · oranye · pink).
Tersedia 3 model klasifikasi seperti di notebook: Logistic Regression (C=10, model terbaik),
Random Forest, dan Gradient Boosting, dengan imputasi + StandardScaler + OneHotEncoder.

Menu:
  Beranda              -> ringkasan KPI bisnis & pelanggan
  Eksplorasi Data      -> segmen pelanggan: sunburst, heatmap, kurva retensi, segmen berisiko
  Prediksi Pelanggan   -> prediksi churn 1 pelanggan + simulasi "bagaimana jika"
  Prediksi Massal      -> prediksi churn dari file CSV + daftar risiko tertinggi
  Evaluasi Model       -> metrik, PR curve, cumulative gains, confusion matrix
  Insight & Rekomendasi-> faktor berpengaruh, temuan data, rekomendasi bisnis
  Clustering           -> K-Means, K-Medoids, K-Modes, K-Prototypes
"""

import math
import os
import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, pairwise_distances, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =========================================================
# KONSTANTA
# =========================================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(APP_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
PKL_FILE = os.path.join(APP_DIR, "telco_churn_model.pkl")
SEED = 42

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ADDON_SERVICES = {
    "OnlineSecurity": "🛡️ Online Security",
    "OnlineBackup": "💾 Online Backup",
    "DeviceProtection": "📱 Device Protection",
    "TechSupport": "🧰 Tech Support",
    "StreamingTV": "📺 Streaming TV",
    "StreamingMovies": "🎬 Streaming Movies",
}

# Palet soft: merah · oranye · pink (teks dibuat gelap agar kontras)
ROSE = "#D9506A"        # merah-rose (churn / aksen kuat)
CORAL = "#EF8274"       # merah koral lembut
ORANGE = "#F2A45F"      # oranye lembut
PEACH = "#FFD3B6"       # peach
PINK = "#F4A6BE"        # pink lembut
SAGE = "#8DB9A6"        # hijau lembut (aksen netral)
CREAM = "#FFF8F3"       # latar utama
TEXT = "#3A2A2E"        # teks utama (gelap)
HEAD = "#962D3E"        # judul (merah tua)
MUTED = "#6E5A5F"       # teks sekunder
GRAD_SCALE = [[0, "#FFF1E6"], [0.45, ORANGE], [0.75, CORAL], [1, ROSE]]
STATUS_COLORS = {"Bertahan": ORANGE, "Churn": ROSE}
COLORWAY = [ROSE, ORANGE, PINK, CORAL, SAGE, "#E8C468", "#A78BCA", "#7FA7D9"]
CLUSTER_COLORS = [ROSE, ORANGE, "#A78BCA", SAGE, PINK, "#E8C468", "#7FA7D9", "#C97B5E"]

st.set_page_config(page_title="Telco Churn Analytics", page_icon="📈", layout="wide")

# =========================================================
# TAMPILAN: CSS + ILUSTRASI EKONOMI × TELEKOMUNIKASI
# =========================================================
HERO_SVG = f"""
<svg width="250" height="130" viewBox="0 0 250 130" xmlns="http://www.w3.org/2000/svg">
  <!-- grafik batang naik -->
  <rect x="10" y="80" width="18" height="40" rx="4" fill="{PEACH}"/>
  <rect x="34" y="64" width="18" height="56" rx="4" fill="{ORANGE}"/>
  <rect x="58" y="48" width="18" height="72" rx="4" fill="{CORAL}"/>
  <rect x="82" y="30" width="18" height="90" rx="4" fill="{ROSE}"/>
  <polyline points="14,70 42,56 66,40 92,20" fill="none" stroke="{HEAD}" stroke-width="3"
            stroke-linecap="round" stroke-linejoin="round"/>
  <polygon points="92,20 82,20 90,29" fill="{HEAD}"/>
  <!-- koin -->
  <g>
    <ellipse cx="128" cy="114" rx="16" ry="5" fill="#E89A3C"/>
    <rect x="112" y="104" width="32" height="10" fill="#F2B866"/>
    <ellipse cx="128" cy="104" rx="16" ry="5" fill="#F7CD8A"/>
    <rect x="112" y="94" width="32" height="10" fill="#F2B866"/>
    <ellipse cx="128" cy="94" rx="16" ry="5" fill="#F7CD8A"/>
    <text x="128" y="98" text-anchor="middle" font-size="8" font-weight="700" fill="#A85F1C">$</text>
  </g>
  <!-- menara sinyal -->
  <g class="tower">
    <path d="M200 40 L184 120 M200 40 L216 120 M188 100 L212 100 M191 84 L209 84 M194 68 L206 68
             M188 100 L209 84 M212 100 L191 84 M191 84 L206 68 M209 84 L194 68"
          stroke="{TEXT}" stroke-width="3" fill="none" stroke-linecap="round"/>
    <circle cx="200" cy="36" r="6" fill="{ROSE}"/>
    <path class="wave w1" d="M186 26 A18 18 0 0 0 186 46" fill="none" stroke="{CORAL}" stroke-width="3" stroke-linecap="round"/>
    <path class="wave w1" d="M214 26 A18 18 0 0 1 214 46" fill="none" stroke="{CORAL}" stroke-width="3" stroke-linecap="round"/>
    <path class="wave w2" d="M176 16 A30 30 0 0 0 176 56" fill="none" stroke="{PINK}" stroke-width="3" stroke-linecap="round"/>
    <path class="wave w2" d="M224 16 A30 30 0 0 1 224 56" fill="none" stroke="{PINK}" stroke-width="3" stroke-linecap="round"/>
  </g>
</svg>
"""

SIDEBAR_SVG = f"""
<svg width="120" height="70" viewBox="0 0 120 70" xmlns="http://www.w3.org/2000/svg">
  <rect x="4" y="2" width="70" height="56" rx="10" fill="#FFFFFF" stroke="{CORAL}" stroke-width="2"/>
  <polyline points="12,46 26,36 38,40 52,22 66,14" fill="none" stroke="{ROSE}" stroke-width="3"
            stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="66" cy="14" r="3.5" fill="{ROSE}"/>
  <rect x="84" y="40" width="6" height="18" rx="2" fill="{PEACH}"/>
  <rect x="94" y="30" width="6" height="28" rx="2" fill="{ORANGE}"/>
  <rect x="104" y="18" width="6" height="40" rx="2" fill="{CORAL}"/>
  <rect x="114" y="6" width="5" height="52" rx="2" fill="{ROSE}"/>
</svg>
"""

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

.stApp {{
    background:
      radial-gradient(circle at 92% 6%, rgba(244,166,190,.28) 0, transparent 32%),
      radial-gradient(circle at 4% 96%, rgba(242,164,95,.22) 0, transparent 36%),
      {CREAM};
}}
[data-testid="stHeader"] {{ background: transparent; }}
.stApp :is(p, li, label, td, th, input, textarea, button) {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}}
.stApp :is(p, li, label) {{ color: {TEXT}; }}
.stApp :is(h1, h2, h3, h4) {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: {HEAD} !important; font-weight: 800 !important; letter-spacing: -.2px;
}}
.stApp h2 {{ font-size: 1.6rem !important; }}
.stApp h3 {{ font-size: 1.2rem !important; }}
.stApp code {{ color: {HEAD}; background: #FFE9E0; }}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] *,
.stApp .stCaption, .stApp small {{ color: {MUTED} !important; opacity: 1 !important; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] a {{ color: {HEAD} !important; }}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #FFEDE3 0%, #FFE3EA 100%);
    border-right: 1px solid #F3CFC3;
}}
[data-testid="stSidebar"] [role="radiogroup"] label {{
    background: #FFFFFF; border: 1px solid #F3CFC3; border-radius: 12px;
    padding: 8px 12px; margin-bottom: 6px; width: 100%;
    transition: all .15s;
}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{
    border-color: {CORAL}; box-shadow: 0 3px 10px rgba(217,80,106,.15);
}}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-weight: 600; color: {TEXT} !important; }}

/* Header */
.banner {{
    background: linear-gradient(115deg, #FFE6D6 0%, #FFDCE5 60%, #FFF1E8 100%);
    border: 1px solid #F3CFC3; border-radius: 24px;
    box-shadow: 0 10px 30px rgba(217,80,106,.12);
    padding: 22px 30px; display: flex; align-items: center; justify-content: space-between;
    gap: 20px; margin-bottom: 18px;
}}
.banner .title {{ font-size: 2rem; font-weight: 800; color: {HEAD}; line-height: 1.2; }}
.banner .sub {{ font-size: 1.05rem; color: {TEXT}; margin-top: 8px; max-width: 720px; }}
.chip {{
    display: inline-block; margin: 10px 6px 0 0; padding: 5px 12px; border-radius: 999px;
    background: #FFFFFF; border: 1px solid #F3CFC3; color: {TEXT}; font-size: .86rem; font-weight: 600;
}}
.tower .wave {{ animation: pulse 1.8s ease-in-out infinite; }}
.tower .w2 {{ animation-delay: .5s; }}
@keyframes pulse {{ 0%,100% {{ opacity: .2; }} 50% {{ opacity: 1; }} }}

/* Kartu statistik */
.card {{
    background: #FFFFFF; border: 1px solid #F3D6CB; border-left: 6px solid {CORAL};
    border-radius: 16px; padding: 14px 16px; margin-bottom: 14px;
    box-shadow: 0 4px 14px rgba(217,80,106,.08); color: {TEXT};
}}
.card.alert {{ border-left-color: {ROSE}; background: #FFF6F7; }}
.card .lbl {{ font-size: .8rem; font-weight: 700; color: {MUTED}; text-transform: uppercase; letter-spacing: .6px; }}
.card .val {{ font-size: 1.45rem; font-weight: 800; color: {HEAD}; margin-top: 4px; }}
.card .note {{ font-size: .95rem; color: {TEXT}; margin-top: 4px; line-height: 1.45; }}

/* Meter (progress bar) */
.meter-wrap {{ margin: 6px 0 14px 0; }}
.meter-label {{ font-size: .88rem; font-weight: 700; color: {TEXT}; margin-bottom: 5px;
                display: flex; justify-content: space-between; }}
.meter {{ height: 14px; background: #FBE3DA; border-radius: 999px; overflow: hidden; }}
.meter > div {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, {ORANGE}, {CORAL}, {ROSE}); }}
.meter.good > div {{ background: linear-gradient(90deg, {PEACH}, {ORANGE}); }}

/* Bar sinyal */
.signal {{ display: inline-flex; align-items: flex-end; gap: 4px; height: 34px; }}
.signal span {{ width: 9px; border-radius: 3px; background: #F6DCD3; }}
.signal span.on {{ background: linear-gradient(180deg, {CORAL}, {ROSE}); }}

/* Checklist target model */
.target {{
    display: inline-block; margin: 4px 8px 4px 0; padding: 8px 14px; border-radius: 12px;
    background: #FFFFFF; border: 1px solid #F3CFC3; color: {TEXT}; font-size: .9rem;
}}
.target.ok {{ border-color: {SAGE}; background: #F1F8F4; }}

/* Metrik bawaan Streamlit */
[data-testid="stMetric"] {{
    background: #FFFFFF; border: 1px solid #F3D6CB; border-top: 4px solid {ORANGE};
    border-radius: 16px; padding: 12px 16px; box-shadow: 0 4px 14px rgba(217,80,106,.08);
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED} !important; font-weight: 700 !important; }}
[data-testid="stMetricValue"] {{ color: {HEAD} !important; font-weight: 800 !important; font-size: 1.6rem !important; }}

/* Tombol */
.stButton > button, .stDownloadButton > button {{
    background: linear-gradient(90deg, {ROSE}, #E0743E) !important;
    border: none !important; border-radius: 12px !important;
    box-shadow: 0 4px 12px rgba(217,80,106,.25) !important; padding: 10px 18px !important;
}}
.stButton > button p, .stDownloadButton > button p {{ color: #FFFFFF !important; font-weight: 700 !important; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ filter: brightness(1.05); transform: translateY(-1px); }}

/* Grafik, tabel, expander, upload */
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{
    background: #FFFFFF; border: 1px solid #F3D6CB; border-radius: 16px; padding: 8px;
    box-shadow: 0 4px 14px rgba(217,80,106,.06);
}}
[data-testid="stExpander"] details {{
    background: #FFFFFF; border: 1px solid #F3D6CB !important; border-radius: 16px !important;
}}
[data-testid="stExpander"] :is(p, li, td, th, summary span) {{ color: {TEXT} !important; }}
[data-testid="stExpander"] table th {{ background: #FFEDE4 !important; }}
[data-testid="stFileUploaderDropzone"] {{ border: 2px dashed {CORAL} !important; background: #FFF4EF !important; }}

.footer {{ text-align: center; font-size: .9rem; color: {MUTED}; padding: 22px 0 8px; }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def html(content: str) -> None:
    # buang indentasi agar Markdown tidak membacanya sebagai blok kode
    st.markdown("\n".join(line.strip() for line in content.splitlines()), unsafe_allow_html=True)


def stat_card(label: str, value: str, note: str = "", alert: bool = False) -> str:
    return (f'<div class="card {"alert" if alert else ""}"><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div>'
            f'{f"<div class=note>{note}</div>" if note else ""}</div>')


def meter(label: str, fraction: float, good: bool = False) -> str:
    pct = max(0.0, min(1.0, fraction)) * 100
    return (f'<div class="meter-wrap"><div class="meter-label"><span>{label}</span><span>{pct:.0f}%</span></div>'
            f'<div class="meter {"good" if good else ""}"><div style="width:{pct:.1f}%"></div></div></div>')


def signal_bars(strength: float) -> str:
    lit = math.ceil(max(0.0, min(1.0, strength)) * 5)
    spans = "".join(f'<span class="{"on" if i < lit else ""}" style="height:{(i + 1) * 6 + 4}px"></span>'
                    for i in range(5))
    return f'<div class="signal">{spans}</div>'


def styled(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=13, color=TEXT),
        title_font=dict(size=16, color=HEAD),
        colorway=COLORWAY, margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(bgcolor="rgba(255,255,255,0.8)", font=dict(color=TEXT)),
    )
    fig.update_xaxes(gridcolor="#F6E2DA", zerolinecolor="#EFCFC4", tickfont=dict(color=TEXT),
                     title_font=dict(color=TEXT))
    fig.update_yaxes(gridcolor="#F6E2DA", zerolinecolor="#EFCFC4", tickfont=dict(color=TEXT),
                     title_font=dict(color=TEXT))
    return fig


def plot(fig: go.Figure, height: int = 380) -> None:
    st.plotly_chart(styled(fig, height), width="stretch")


# =========================================================
# DATA & MODEL
# =========================================================
def preprocess_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """Cleaning dari notebook: TotalCharges ke numerik, hapus ID, label target."""
    out = frame.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out = out.drop(columns=["customerID"], errors="ignore")
    if "Churn" in out and not pd.api.types.is_numeric_dtype(out["Churn"]):
        out["Churn"] = (out["Churn"].astype(str).str.strip() == "Yes").astype(int)
    return out


MODEL_INFO = {
    "Logistic Regression": "Model terbaik di notebook (F1 tertinggi), mudah dijelaskan lewat koefisien.",
    "Random Forest": "Gabungan 200 pohon keputusan, menangkap pola non-linear.",
    "Gradient Boosting": "Pohon keputusan bertahap, ROC-AUC tertinggi saat cross-validation.",
}


def make_model(name: str = "Logistic Regression") -> Pipeline:
    transformer = ColumnTransformer(transformers=[
        ("numeric", Pipeline([("fill", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("categorical", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                           drop="if_binary"))]), CATEGORICAL_FEATURES),
    ])
    classifiers = {
        "Logistic Regression": LogisticRegression(C=10, max_iter=1000, class_weight="balanced",
                                                  random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    return Pipeline([("prep", transformer), ("model", classifiers[name])])


@st.cache_data
def read_raw():
    return pd.read_csv(CSV_FILE) if os.path.isfile(CSV_FILE) else None


@st.cache_data
def read_dataset():
    raw = read_raw()
    return None if raw is None else preprocess_raw(raw)


@st.cache_resource(show_spinner="📈 Menyiapkan 3 model prediksi...")
def get_trained_models():
    """
    Logistic Regression: pakai .pkl dari notebook bila bisa dimuat, jika tidak dilatih dari CSV.
    Random Forest & Gradient Boosting: dilatih dari CSV dengan pipeline yang sama.
    """
    data = read_dataset()
    bundle = {"models": {}, "origin": {}, "test": None}

    if os.path.isfile(PKL_FILE):
        try:
            bundle["models"]["Logistic Regression"] = joblib.load(PKL_FILE)
            bundle["origin"]["Logistic Regression"] = "model tersimpan (.pkl)"
        except Exception:
            pass

    if data is None:
        return bundle

    X, y = data[ALL_FEATURES], data["Churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    for name in MODEL_INFO:
        if name not in bundle["models"]:
            bundle["models"][name] = make_model(name).fit(X_tr, y_tr)
            bundle["origin"][name] = "dilatih dari dataset CSV"
    bundle["test"] = (X_te, y_te.to_numpy())
    return bundle


def tenure_group(tenure: int) -> str:
    if tenure < 12:
        return "Baru (< 1 thn)"
    if tenure < 24:
        return "1–2 tahun"
    if tenure < 48:
        return "2–4 tahun"
    return "> 4 tahun"


def risk_label(prob: float) -> str:
    if prob < 0.35:
        return "🟢 Risiko Rendah"
    if prob < 0.65:
        return "🟠 Risiko Sedang"
    return "🔴 Risiko Tinggi"


def retention_tips(c: dict) -> list[tuple[str, str]]:
    tips = []
    if c["Contract"] == "Month-to-month":
        tips.append(("📝 Tawarkan kontrak panjang", "Diskon khusus untuk pindah ke kontrak 1 atau 2 tahun."))
    if c["tenure"] <= 6:
        tips.append(("🎁 Program pelanggan baru", "Bonus kuota atau voucher di bulan-bulan awal."))
    if c["PaymentMethod"] == "Electronic check":
        tips.append(("💳 Pembayaran otomatis", "Cashback jika beralih ke autodebet atau kartu kredit."))
    if c["InternetService"] == "Fiber optic":
        tips.append(("📶 Cek kualitas jaringan", "Survei kepuasan & evaluasi harga paket fiber."))
    if c["TechSupport"] == "No":
        tips.append(("🧰 Gratis Tech Support", "Uji coba layanan Tech Support selama 1 bulan."))
    if c["OnlineSecurity"] == "No":
        tips.append(("🛡️ Paket Online Security", "Tawarkan bundling keamanan dengan harga hemat."))
    if c["MonthlyCharges"] > 80:
        tips.append(("💰 Paket lebih hemat", "Rekomendasikan paket dengan tagihan lebih sesuai."))
    return tips


def clean_name(n: str) -> str:
    n = n.split("__", 1)[-1]
    for c in CATEGORICAL_FEATURES:
        if n.startswith(c + "_"):
            return f"{c} = {n[len(c) + 1:]}"
    return n


# =========================================================
# HALAMAN: BERANDA
# =========================================================
def page_home(data):
    html("## 🏠 Beranda")
    st.write("Ringkasan kondisi pelanggan dan dampaknya terhadap pendapatan perusahaan 📊")
    if data is None:
        st.warning("⚠️ Dataset belum tersedia. Masukkan file CSV ke repository untuk melihat ringkasan.")
        return

    churn_rate = data["Churn"].mean()
    lost = data.loc[data["Churn"] == 1, "MonthlyCharges"].sum()
    total_rev = data["MonthlyCharges"].sum()
    cols = st.columns(4)
    cards = [
        ("Total Pelanggan", f"{len(data):,}", "pelanggan dalam dataset", False),
        ("Pelanggan Churn", f"{int(data['Churn'].sum()):,}", f"{churn_rate:.1%} berhenti berlangganan", True),
        ("Rata-rata Tenure", f"{data['tenure'].mean():.0f} bulan", "lama berlangganan", False),
        ("Pendapatan Hilang", f"${lost:,.0f}", f"per bulan ({lost / total_rev:.1%} dari total)", True),
    ]
    for col, (lbl, val, note, alert) in zip(cols, cards):
        col.markdown(stat_card(lbl, val, note, alert), unsafe_allow_html=True)

    html(meter("📶 Tingkat retensi pelanggan (bertahan)", 1 - churn_rate, good=True))

    left, right = st.columns([1.3, 1])
    with left:
        tg = data.assign(Kelompok=pd.cut(data["tenure"], [-1, 11, 23, 47, 100],
                                         labels=["Baru (< 1 thn)", "1–2 tahun", "2–4 tahun", "> 4 tahun"]))
        rk = tg.groupby("Kelompok", observed=False).agg(Jumlah=("Churn", "size"),
                                                        ChurnRate=("Churn", "mean")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=rk["Kelompok"], y=rk["Jumlah"], name="Jumlah pelanggan",
                    marker=dict(color=rk["ChurnRate"], colorscale=GRAD_SCALE))
        fig.add_scatter(x=rk["Kelompok"], y=rk["ChurnRate"], name="Churn rate", yaxis="y2",
                        mode="lines+markers+text", text=rk["ChurnRate"].map("{:.0%}".format),
                        textposition="top center", textfont=dict(color=HEAD),
                        line=dict(color=HEAD, width=3), marker=dict(size=10))
        fig.update_layout(title="⏳ Jumlah Pelanggan & Churn Rate per Lama Berlangganan",
                          yaxis2=dict(overlaying="y", side="right", tickformat=".0%",
                                      showgrid=False, range=[0, 1]))
        plot(fig, 400)
    with right:
        svc = data.assign(Status=data["Churn"].map({0: "Bertahan", 1: "Churn"}))
        cnt = svc.groupby(["InternetService", "Status"]).size().reset_index(name="Jumlah")
        fig = px.bar(cnt, x="Jumlah", y="InternetService", color="Status", orientation="h",
                     color_discrete_map=STATUS_COLORS, barmode="stack",
                     title="🌐 Pelanggan per Jenis Internet")
        plot(fig, 400)

    html("### 🎯 Fokus Utama Bisnis")
    m2m = data.loc[data["Contract"] == "Month-to-month", "Churn"].mean()
    fib = data.loc[data["InternetService"] == "Fiber optic", "Churn"].mean()
    new = data.loc[data["tenure"] < 12, "Churn"].mean()
    c1, c2, c3 = st.columns(3)
    c1.markdown(stat_card("Fokus 1 · Kontrak", f"{m2m:.0%} churn",
                          "Pelanggan kontrak bulanan paling sering berhenti"), unsafe_allow_html=True)
    c2.markdown(stat_card("Fokus 2 · Fiber optic", f"{fib:.0%} churn",
                          "Perlu evaluasi kualitas & harga layanan fiber"), unsafe_allow_html=True)
    c3.markdown(stat_card("Fokus 3 · Pelanggan baru", f"{new:.0%} churn",
                          "Pelanggan < 12 bulan perlu program onboarding"), unsafe_allow_html=True)


# =========================================================
# HALAMAN: EKSPLORASI DATA
# =========================================================
def page_explore(data):
    html("## 🔎 Eksplorasi Data")
    st.write("Melihat pola churn berdasarkan segmen pelanggan, jenis kontrak, dan metode pembayaran.")
    if data is None:
        st.warning("⚠️ Dataset dibutuhkan untuk eksplorasi data.")
        return

    sb = data.groupby(["Contract", "InternetService"]).agg(
        Jumlah=("Churn", "size"), ChurnRate=("Churn", "mean")).reset_index()
    a, b = st.columns(2)
    with a:
        fig = px.sunburst(sb, path=["Contract", "InternetService"], values="Jumlah",
                          color="ChurnRate", color_continuous_scale=GRAD_SCALE,
                          title="🧭 Komposisi Pelanggan: Kontrak → Internet")
        fig.update_traces(marker=dict(line=dict(color="#FFFFFF", width=2)),
                          insidetextfont=dict(color=TEXT))
        plot(fig, 430)
    with b:
        pivot = data.pivot_table(index="Contract", columns="PaymentMethod", values="Churn", aggfunc="mean")
        fig = px.imshow(pivot, text_auto=".0%", color_continuous_scale=GRAD_SCALE,
                        aspect="auto", title="🔥 Churn Rate: Kontrak × Metode Pembayaran")
        fig.update_xaxes(tickangle=-20)
        plot(fig, 430)

    html("### ⚠️ Segmen dengan Risiko Churn Tertinggi")
    st.caption("Kombinasi Kontrak + Internet + Pembayaran dengan churn rate tertinggi (minimal 30 pelanggan).")
    seg = (data.groupby(["Contract", "InternetService", "PaymentMethod"])
           .agg(Jumlah=("Churn", "size"), ChurnRate=("Churn", "mean"),
                Tagihan=("MonthlyCharges", "mean")).reset_index())
    seg = seg[seg["Jumlah"] >= 30].nlargest(3, "ChurnRate")
    if seg.empty:
        st.info("Belum ada segmen dengan ≥ 30 pelanggan.")
    else:
        cols = st.columns(len(seg))
        for i, (col, (_, s)) in enumerate(zip(cols, seg.iterrows())):
            col.markdown(
                stat_card(f"Segmen #{i + 1}", f"{s['ChurnRate']:.0%} churn",
                          f"{s['Contract']} · {s['InternetService']}<br>{s['PaymentMethod']}<br>"
                          f"👥 {s['Jumlah']} pelanggan · 💵 ${s['Tagihan']:.0f}/bulan", alert=True)
                + meter("Churn rate", s["ChurnRate"]),
                unsafe_allow_html=True)

    html("### ⏳ Kurva Retensi")
    by_t = data.groupby("tenure")["Churn"].agg(["mean", "size"]).reset_index()
    by_t["smooth"] = by_t["mean"].rolling(6, min_periods=1, center=True).mean()
    fig = go.Figure()
    fig.add_bar(x=by_t["tenure"], y=by_t["size"], yaxis="y2", name="Jumlah pelanggan",
                marker_color="rgba(242,164,95,.35)")
    fig.add_scatter(x=by_t["tenure"], y=by_t["smooth"], fill="tozeroy", mode="lines",
                    line=dict(color=ROSE, width=3), fillcolor="rgba(217,80,106,.15)",
                    name="Churn rate (rata-rata bergerak)")
    fig.update_layout(title="Churn rate per bulan berlangganan",
                      xaxis_title="Tenure (bulan)", yaxis=dict(tickformat=".0%"),
                      yaxis2=dict(overlaying="y", side="right", showgrid=False))
    plot(fig, 400)

    html("### 🧩 Churn Rate per Atribut")
    feat = st.selectbox("Pilih atribut",
                        ["PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling",
                         "Partner", "Dependents", "SeniorCitizen", "gender", "MultipleLines"])
    a, b = st.columns([1.3, 1])
    with a:
        rate = data.groupby(feat)["Churn"].mean().sort_values().reset_index()
        rate[feat] = rate[feat].astype(str)
        fig = px.bar(rate, x="Churn", y=feat, orientation="h", text_auto=".1%",
                     color="Churn", color_continuous_scale=GRAD_SCALE, title=f"Churn rate per {feat}")
        fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%")
        plot(fig, 340)
    with b:
        fig = px.violin(data.assign(Status=data["Churn"].map({0: "Bertahan", 1: "Churn"})),
                        x="Status", y="MonthlyCharges", color="Status", box=True,
                        color_discrete_map=STATUS_COLORS, title="💵 Sebaran Tagihan Bulanan")
        fig.update_layout(showlegend=False)
        plot(fig, 340)


# =========================================================
# HALAMAN: PREDIKSI PELANGGAN
# =========================================================
def page_predict(model, model_name, all_models, cutoff):
    html("## 🔮 Prediksi Pelanggan")
    st.write("Isi data pelanggan, lalu klik **Prediksi** untuk melihat peluang pelanggan berhenti berlangganan (churn).")
    st.caption(f"🤖 Model yang digunakan: **{model_name}** (ganti di sidebar bagian Pengaturan Prediksi)")

    with st.expander("👤 Profil pelanggan", expanded=True):
        a, b, c = st.columns(3)
        gender = a.radio("Gender", ["Female", "Male"], horizontal=True)
        senior = b.radio("Usia ≥ 65 tahun?", ["No", "Yes"], horizontal=True)
        partner = c.radio("Punya pasangan?", ["No", "Yes"], horizontal=True)
        dependents = a.radio("Punya tanggungan?", ["No", "Yes"], horizontal=True)
        tenure = st.slider("⏳ Lama berlangganan (bulan)", 0, 72, 4)

    with st.expander("📡 Layanan yang digunakan", expanded=True):
        a, b = st.columns(2)
        phone = a.radio("📞 Layanan telepon", ["Yes", "No"], horizontal=True)
        multi = (b.radio("Lebih dari satu saluran?", ["No", "Yes"], horizontal=True)
                 if phone == "Yes" else "No phone service")
        internet = st.radio("🌐 Jenis internet", ["Fiber optic", "DSL", "No"], horizontal=True)
        if internet == "No":
            addons = {k: "No internet service" for k in ADDON_SERVICES}
            st.info("Tanpa internet, layanan tambahan tidak tersedia.")
        else:
            chosen = st.multiselect("Layanan tambahan yang aktif", list(ADDON_SERVICES.values()))
            addons = {k: ("Yes" if v in chosen else "No") for k, v in ADDON_SERVICES.items()}

    with st.expander("💳 Kontrak & tagihan", expanded=True):
        a, b = st.columns(2)
        contract = a.selectbox("Durasi kontrak", ["Month-to-month", "One year", "Two year"])
        paperless = b.selectbox("Tagihan elektronik?", ["Yes", "No"])
        payment = st.selectbox("Cara pembayaran", ["Electronic check", "Mailed check",
                                                   "Bank transfer (automatic)", "Credit card (automatic)"])
        a, b = st.columns(2)
        monthly = a.number_input("Tagihan per bulan ($)", 0.0, 200.0, 90.0, step=1.0)
        auto_total = b.checkbox("Hitung total otomatis", value=True)
        total = monthly * tenure if auto_total else b.number_input(
            "Total tagihan ($)", 0.0, 20000.0, monthly * tenure, step=10.0)

    if not st.button("🔮 Prediksi", width="stretch"):
        return

    customer = {
        "SeniorCitizen": int(senior == "Yes"), "tenure": tenure,
        "MonthlyCharges": monthly, "TotalCharges": total,
        "gender": gender, "Partner": partner, "Dependents": dependents,
        "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
        **addons, "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
    }
    row = pd.DataFrame([customer])[ALL_FEATURES]
    prob = float(model.predict_proba(row)[0, 1])
    churn = prob >= cutoff

    st.divider()
    a, b = st.columns([1.4, 1])
    with a:
        if churn:
            st.error(f"### 🔴 Diprediksi CHURN\nPelanggan ini berpeluang **{prob:.1%}** berhenti berlangganan.")
        else:
            st.success(f"### 🟢 Diprediksi BERTAHAN\nPeluang pelanggan ini berhenti berlangganan hanya **{prob:.1%}**.")
        html(meter("Peluang churn", prob))
        html(meter("Peluang bertahan", 1 - prob, good=True))
        st.caption(f"Pelanggan diprediksi churn jika peluangnya ≥ ambang batas {cutoff:.2f} (atur di sidebar).")
    with b:
        html(stat_card("Lama berlangganan", tenure_group(tenure), f"{tenure} bulan"))
        html(stat_card("Tingkat risiko", risk_label(prob), f"Peluang churn {prob:.1%}", alert=churn))
        html(f'<div class="card"><div class="lbl">Kekuatan loyalitas</div>'
             f'<div style="margin-top:8px">{signal_bars(1 - prob)}</div></div>')

    html("### 🤖 Hasil dari Setiap Model")
    st.caption("Sebagai pembanding: bagaimana jika pelanggan yang sama diprediksi dengan model lain?")
    cmp_rows = []
    for nm, mdl in all_models.items():
        p_ = float(mdl.predict_proba(row)[0, 1])
        cmp_rows.append({"Model": ("✅ " if nm == model_name else "") + nm, "Peluang churn": p_,
                         "Hasil prediksi": "🔴 Churn" if p_ >= cutoff else "🟢 Bertahan",
                         "Tingkat risiko": risk_label(p_)})
    st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True,
                 column_config={"Peluang churn": st.column_config.ProgressColumn(
                     "Peluang churn", min_value=0.0, max_value=1.0, format="%.2f")})
    agree = len({r["Hasil prediksi"] for r in cmp_rows}) == 1
    st.caption("✔️ Ketiga model sepakat." if agree else
               "⚠️ Model tidak sepakat, artinya pelanggan ini berada di area abu-abu dan perlu dicek lebih lanjut.")

    html("### 🧪 Simulasi: Bagaimana Jika...")
    st.caption("Melihat perubahan peluang churn jika satu hal diubah, sementara data lain tetap sama.")
    a, b = st.columns(2)
    with a:
        sims = []
        for k in ["Month-to-month", "One year", "Two year"]:
            r = row.copy()
            r["Contract"] = k
            sims.append({"Kontrak": k, "Peluang": float(model.predict_proba(r)[0, 1])})
        sdf = pd.DataFrame(sims)
        fig = px.bar(sdf, x="Kontrak", y="Peluang", text_auto=".0%", color="Peluang",
                     color_continuous_scale=GRAD_SCALE, title="📝 ...jenis kontrak diganti?")
        fig.add_hline(y=cutoff, line_dash="dot", line_color=TEXT, annotation_text="ambang batas")
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(tickformat=".0%", range=[0, 1]))
        plot(fig, 340)
    with b:
        months = np.arange(0, 73, 3)
        grid = pd.concat([row] * len(months), ignore_index=True)
        grid["tenure"] = months
        grid["TotalCharges"] = months * monthly
        curve = model.predict_proba(grid[ALL_FEATURES])[:, 1]
        fig = go.Figure()
        fig.add_scatter(x=months, y=curve, mode="lines+markers", fill="tozeroy",
                        line=dict(color=CORAL, width=3), fillcolor="rgba(239,130,116,.18)",
                        marker=dict(size=7, color=ROSE), name="Peluang churn")
        fig.add_scatter(x=[tenure], y=[prob], mode="markers", name="Posisi sekarang",
                        marker=dict(symbol="star", size=18, color=ORANGE, line=dict(color=HEAD, width=2)))
        fig.update_layout(title="⏳ ...pelanggan bertahan lebih lama?",
                          xaxis_title="Tenure (bulan)", yaxis=dict(tickformat=".0%", range=[0, 1]))
        plot(fig, 340)

    tips = retention_tips(customer)
    if tips:
        html("### 💡 Rekomendasi Retensi")
        cols = st.columns(3)
        for i, (name, desc) in enumerate(tips):
            cols[i % 3].markdown(stat_card("Rekomendasi", name, desc), unsafe_allow_html=True)

    st.download_button("⬇️ Unduh hasil prediksi",
                       row.assign(peluang_churn=round(prob, 4),
                                  prediksi="Churn" if churn else "Bertahan").to_csv(index=False),
                       file_name="hasil_prediksi.csv", mime="text/csv")


# =========================================================
# HALAMAN: PREDIKSI MASSAL
# =========================================================
def page_bulk(model, model_name, cutoff, raw):
    html("## 📂 Prediksi Massal")
    st.write("Prediksi churn untuk banyak pelanggan sekaligus dari file CSV.")
    st.caption(f"🤖 Model yang digunakan: **{model_name}**")

    with st.expander("📋 Format kolom yang dibutuhkan"):
        st.code(", ".join(ALL_FEATURES))
        st.caption("Kolom `customerID` dan `Churn` opsional. Jika `Churn` ada, akurasi prediksi ditampilkan.")

    src = st.radio("Sumber data", ["📤 Upload CSV", "🎲 Ambil 300 pelanggan acak dari dataset"], horizontal=True)
    df_in = None
    if src.startswith("📤"):
        file = st.file_uploader("File CSV", type="csv")
        if file is not None:
            df_in = pd.read_csv(file)
    elif raw is not None:
        seed = st.number_input("Seed acak", 0, 9999, 2024)
        df_in = raw.sample(min(300, len(raw)), random_state=int(seed)).reset_index(drop=True)
    else:
        st.warning("Dataset tidak tersedia, gunakan upload CSV.")

    if df_in is None:
        return
    lacking = set(ALL_FEATURES) - set(df_in.columns)
    if lacking:
        st.error("❌ Kolom belum lengkap: " + ", ".join(sorted(lacking)))
        return

    clean = preprocess_raw(df_in)
    probs = model.predict_proba(clean[ALL_FEATURES])[:, 1]
    df_out = df_in.assign(peluang_churn=probs.round(4),
                          prediksi=np.where(probs >= cutoff, "Churn", "Bertahan"),
                          risiko=[risk_label(p) for p in probs],
                          lama_berlangganan=[tenure_group(int(t)) for t in clean["tenure"]])

    n_churn = int((probs >= cutoff).sum())
    cols = st.columns(4)
    cols[0].metric("Jumlah pelanggan", len(df_out))
    cols[1].metric("Diprediksi churn", n_churn)
    cols[2].metric("Persentase churn", f"{n_churn / len(df_out):.1%}")
    cols[3].metric("Pendapatan berisiko/bulan", f"${clean.loc[probs >= cutoff, 'MonthlyCharges'].sum():,.0f}")

    if "Churn" in clean and clean["Churn"].notna().all():
        acc = accuracy_score(clean["Churn"].astype(int), (probs >= cutoff).astype(int))
        st.success(f"🎯 File berisi label asli. Akurasi prediksi: **{acc:.1%}**")

    a, b = st.columns(2)
    with a:
        tm = df_out.groupby(["risiko", "lama_berlangganan"]).size().reset_index(name="Jumlah")
        fig = px.treemap(tm, path=["risiko", "lama_berlangganan"], values="Jumlah", color="Jumlah",
                         color_continuous_scale=GRAD_SCALE, title="🧱 Tingkat Risiko × Lama Berlangganan")
        fig.update_traces(marker=dict(line=dict(color="#FFFFFF", width=2)), textfont=dict(color=TEXT))
        plot(fig, 380)
    with b:
        fig = px.histogram(df_out, x="peluang_churn", nbins=20, color="prediksi",
                           color_discrete_map=STATUS_COLORS, title="📊 Distribusi Peluang Churn")
        fig.add_vline(x=cutoff, line_dash="dot", line_color=TEXT, annotation_text="ambang batas")
        plot(fig, 380)

    html("### 🚨 10 Pelanggan dengan Risiko Churn Tertinggi")
    top = df_out.nlargest(10, "peluang_churn").reset_index(drop=True)
    top.insert(0, "No", range(1, len(top) + 1))
    show_cols = ["No"] + (["customerID"] if "customerID" in top else []) + [
        "lama_berlangganan", "Contract", "InternetService", "MonthlyCharges", "peluang_churn", "risiko"]
    st.dataframe(top[show_cols], width="stretch", hide_index=True,
                 column_config={"peluang_churn": st.column_config.ProgressColumn(
                     "Peluang churn", min_value=0.0, max_value=1.0, format="%.2f")})

    with st.expander("📜 Semua hasil prediksi"):
        only_churn = st.toggle("Tampilkan hanya yang diprediksi churn")
        view = df_out[df_out["prediksi"] == "Churn"] if only_churn else df_out
        st.dataframe(view.sort_values("peluang_churn", ascending=False), width="stretch", hide_index=True)

    st.download_button("⬇️ Unduh hasil prediksi massal", df_out.to_csv(index=False),
                       file_name="hasil_prediksi_massal.csv", mime="text/csv")


# =========================================================
# HALAMAN: EVALUASI MODEL
# =========================================================
def page_evaluation(bundle, model_name, cutoff):
    html("## 📊 Evaluasi Model")
    if bundle["test"] is None:
        st.warning("⚠️ Dataset dibutuhkan untuk mengevaluasi model.")
        return
    X_te, y = bundle["test"]
    prob = bundle["models"][model_name].predict_proba(X_te)[:, 1]
    pred = (prob >= cutoff).astype(int)
    st.caption(f"Model: **{model_name}** · data uji {len(y):,} pelanggan (20%) · ambang batas {cutoff:.2f}")

    scores = {
        "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0), "F1-score": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, prob), "PR-AUC": average_precision_score(y, prob),
    }
    cols = st.columns(6)
    for col, (k, v) in zip(cols, scores.items()):
        col.metric(k, f"{v:.3f}")

    with st.expander("ℹ️ Arti setiap metrik"):
        st.markdown(
            "- **Accuracy**: persentase prediksi yang benar dari semua pelanggan.\n"
            "- **Precision**: dari pelanggan yang diprediksi churn, berapa persen yang benar-benar churn.\n"
            "- **Recall**: dari pelanggan yang benar-benar churn, berapa persen yang berhasil terdeteksi.\n"
            "- **F1-score**: keseimbangan precision & recall.\n"
            "- **ROC-AUC / PR-AUC**: kemampuan model membedakan pelanggan churn vs bertahan (1 = sempurna).")

    html("### ✅ Target Kualitas Model")
    targets = [
        ("ROC-AUC ≥ 0.80", scores["ROC-AUC"] >= 0.80),
        ("Recall ≥ 0.70", scores["Recall"] >= 0.70),
        ("F1-score ≥ 0.60", scores["F1-score"] >= 0.60),
        ("Accuracy ≥ 0.80", scores["Accuracy"] >= 0.80),
        ("Precision ≥ 0.65", scores["Precision"] >= 0.65),
    ]
    html("".join(f'<span class="target {"ok" if ok else ""}">{"✅" if ok else "⬜"} {name}</span>'
                 for name, ok in targets))
    st.write("")

    a, b = st.columns(2)
    with a:
        order = np.argsort(-prob)
        captured = np.cumsum(y[order]) / y.sum()
        share = np.arange(1, len(y) + 1) / len(y)
        fig = go.Figure()
        fig.add_scatter(x=share, y=captured, mode="lines", name="Model",
                        line=dict(color=ROSE, width=3), fill="tozeroy", fillcolor="rgba(217,80,106,.12)")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak", line=dict(color=MUTED, dash="dot"))
        idx20 = max(int(0.2 * len(y)) - 1, 0)
        fig.add_annotation(x=0.2, y=captured[idx20], text=f"20% teratas → {captured[idx20]:.0%} pelanggan churn",
                           showarrow=True, arrowcolor=TEXT, font=dict(color=TEXT),
                           bgcolor="rgba(255,255,255,.85)")
        fig.update_layout(title="📈 Cumulative Gains",
                          xaxis=dict(title="% pelanggan yang dihubungi (urut risiko)", tickformat=".0%"),
                          yaxis=dict(title="% pelanggan churn yang tertangkap", tickformat=".0%"))
        plot(fig, 400)
    with b:
        p, r, _ = precision_recall_curve(y, prob)
        fig = go.Figure()
        fig.add_scatter(x=r, y=p, mode="lines", line=dict(color=ORANGE, width=3),
                        fill="tozeroy", fillcolor="rgba(242,164,95,.15)", name="PR curve")
        fig.add_hline(y=y.mean(), line_dash="dot", line_color=MUTED, annotation_text="baseline")
        fig.add_scatter(x=[scores["Recall"]], y=[scores["Precision"]], mode="markers",
                        marker=dict(symbol="star", size=18, color=ROSE, line=dict(color=HEAD, width=1)),
                        name="Ambang batas sekarang")
        fig.update_layout(title=f"🎯 Precision–Recall Curve (AP {scores['PR-AUC']:.3f})",
                          xaxis_title="Recall", yaxis_title="Precision")
        plot(fig, 400)

    a, b = st.columns([1, 1.2])
    with a:
        cm = confusion_matrix(y, pred)
        labels = [["✅ Bertahan, tebakan benar", "⚠️ Salah alarm"],
                  ["❌ Churn tidak terdeteksi", "🎯 Churn terdeteksi"]]
        text = [[f"{labels[i][j]}<br><b>{cm[i, j]}</b>" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(z=cm, x=["Prediksi: Bertahan", "Prediksi: Churn"],
                                   y=["Aktual: Bertahan", "Aktual: Churn"], text=text,
                                   texttemplate="%{text}", textfont=dict(color=TEXT),
                                   colorscale=[[0, "#FFF1E6"], [1, PINK]], showscale=False))
        fig.update_layout(title="🧩 Confusion Matrix", yaxis_autorange="reversed")
        plot(fig, 380)
    with b:
        rows = []
        for t in np.round(np.arange(0.1, 0.91, 0.05), 2):
            pt = (prob >= t).astype(int)
            rows.append({"Ambang": t, "Dihubungi": pt.sum(),
                         "Churn tertangkap": int(((pt == 1) & (y == 1)).sum())})
        tdf = pd.DataFrame(rows)
        fig = go.Figure()
        fig.add_bar(x=tdf["Ambang"], y=tdf["Dihubungi"], name="Pelanggan yang perlu dihubungi",
                    marker_color="rgba(242,164,95,.55)")
        fig.add_bar(x=tdf["Ambang"], y=tdf["Churn tertangkap"], name="Pelanggan churn tertangkap",
                    marker_color=ROSE)
        fig.add_vline(x=cutoff, line_dash="dot", line_color=TEXT)
        fig.update_layout(title="⚖️ Pengaruh Ambang Batas: Biaya Kampanye vs Hasil", barmode="overlay",
                          xaxis_title="Ambang batas")
        plot(fig, 380)

    html("### ⚖️ Perbandingan 3 Model Klasifikasi (data uji)")
    st.caption(f"Semua model dievaluasi pada data uji yang sama dengan ambang batas {cutoff:.2f}.")
    rows, curves = [], {}
    for nm, mdl in bundle["models"].items():
        pr = mdl.predict_proba(X_te)[:, 1]
        pd_ = (pr >= cutoff).astype(int)
        rows.append({"Model": nm, "Accuracy": accuracy_score(y, pd_),
                     "Precision": precision_score(y, pd_, zero_division=0),
                     "Recall": recall_score(y, pd_, zero_division=0),
                     "F1-score": f1_score(y, pd_, zero_division=0),
                     "ROC-AUC": roc_auc_score(y, pr), "PR-AUC": average_precision_score(y, pr)})
        curves[nm] = precision_recall_curve(y, pr)
    mdf = pd.DataFrame(rows).set_index("Model")
    a, b = st.columns([1.1, 1])
    with a:
        fig = px.imshow(mdf, text_auto=".3f", color_continuous_scale=GRAD_SCALE, aspect="auto",
                        title="🧮 Skor Setiap Model (semakin gelap semakin baik)")
        fig.update_traces(textfont=dict(color=TEXT))
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
        plot(fig, 300)
        best = {col: mdf[col].idxmax() for col in mdf.columns}
        st.caption("🏅 Terbaik per metrik: " + " · ".join(f"{k}: **{v}**" for k, v in best.items()))
    with b:
        fig = go.Figure()
        for (nm, (pp, rr, _)), col in zip(curves.items(), [ROSE, ORANGE, "#A78BCA"]):
            fig.add_scatter(x=rr, y=pp, mode="lines", name=nm, line=dict(color=col, width=3))
        fig.add_hline(y=y.mean(), line_dash="dot", line_color=MUTED, annotation_text="baseline")
        fig.update_layout(title="🎯 Precision–Recall Curve 3 Model", xaxis_title="Recall", yaxis_title="Precision")
        plot(fig, 300)

    html("### 📓 Perbandingan Model dari Notebook (5-fold Cross-Validation)")
    st.dataframe(pd.DataFrame({
        "Model": ["Gradient Boosting", "Logistic Regression ⭐", "Random Forest"],
        "Accuracy": [0.8033, 0.7488, 0.7888], "F1-score": [0.5902, 0.6286, 0.5439],
        "ROC-AUC": [0.8478, 0.8459, 0.8247],
    }), width="stretch", hide_index=True)
    st.caption("⭐ Logistic Regression dipilih karena F1-score tertinggi & mudah dijelaskan. "
               "Hasil tuning GridSearchCV: C = 10. Di data uji notebook: Accuracy 0.7402 · F1 0.6155 · ROC-AUC 0.8406.")


# =========================================================
# HALAMAN: INSIGHT & REKOMENDASI
# =========================================================
def page_insight(model, model_name, data):
    html("## 💡 Insight & Rekomendasi")

    html("### 📌 Faktor yang Paling Memengaruhi Churn")
    st.caption(f"🤖 Berdasarkan model: **{model_name}** (ganti di sidebar)")
    try:
        names = [clean_name(n) for n in model.named_steps["prep"].get_feature_names_out()]
        clf = model.named_steps["model"]
        n = st.slider("Jumlah faktor ditampilkan", 3, 12, 7)
        if hasattr(clf, "coef_"):
            coefs = pd.Series(clf.coef_[0], index=names)
            top = pd.concat([coefs.nsmallest(n), coefs.nlargest(n)]).sort_values()
            df_c = top.reset_index()
            df_c.columns = ["Faktor", "Koefisien"]
            df_c["Efek"] = np.where(df_c["Koefisien"] > 0, "Menaikkan peluang churn", "Menurunkan peluang churn")
            fig = px.bar(df_c, x="Koefisien", y="Faktor", orientation="h", color="Efek",
                         color_discrete_map={"Menaikkan peluang churn": ROSE, "Menurunkan peluang churn": ORANGE})
            fig.update_layout(yaxis_title=None, legend_title=None)
            plot(fig, 120 + 34 * len(df_c))
            st.caption("Koefisien Logistic Regression: positif = menaikkan peluang churn, negatif = menurunkannya.")
        else:
            imp = pd.Series(clf.feature_importances_, index=names).nlargest(n * 2).sort_values()
            df_i = imp.reset_index()
            df_i.columns = ["Faktor", "Tingkat kepentingan"]
            fig = px.bar(df_i, x="Tingkat kepentingan", y="Faktor", orientation="h",
                         color="Tingkat kepentingan", color_continuous_scale=GRAD_SCALE)
            fig.update_layout(yaxis_title=None, coloraxis_showscale=False)
            plot(fig, 120 + 34 * len(df_i))
            st.caption(f"Feature importance {model_name}: seberapa sering & seberapa besar sebuah faktor dipakai "
                       "model untuk memisahkan pelanggan churn dan bertahan (tidak menunjukkan arah naik/turun).")
    except Exception:
        st.info("Grafik faktor tidak tersedia untuk model ini.")

    html("### 🔍 Temuan dari Data")
    if data is not None:
        r = lambda col, val: data.loc[data[col] == val, "Churn"].mean()  # noqa: E731
        findings = [
            ("Kontrak", f"Month-to-month churn {r('Contract', 'Month-to-month'):.0%}, "
                        f"kontrak 2 tahun hanya {r('Contract', 'Two year'):.0%}."),
            ("Pelanggan baru", f"Pelanggan dengan tenure ≤ 12 bulan churn "
                               f"{data.loc[data['tenure'] <= 12, 'Churn'].mean():.0%}."),
            ("Jenis internet", f"Fiber optic churn {r('InternetService', 'Fiber optic'):.0%} "
                               f"vs DSL {r('InternetService', 'DSL'):.0%}."),
            ("Pembayaran", f"Pembayar electronic check churn {r('PaymentMethod', 'Electronic check'):.0%}."),
            ("Tech Support", f"Tanpa Tech Support {r('TechSupport', 'No'):.0%} "
                             f"vs dengan Tech Support {r('TechSupport', 'Yes'):.0%}."),
            ("Tagihan elektronik", f"Paperless billing churn {r('PaperlessBilling', 'Yes'):.0%} "
                                   f"vs {r('PaperlessBilling', 'No'):.0%}."),
        ]
        cols = st.columns(3)
        for i, (title, body) in enumerate(findings):
            cols[i % 3].markdown(stat_card(f"Temuan {i + 1}", title, body, alert=i % 2 == 0),
                                 unsafe_allow_html=True)

    html("### 🎯 Rekomendasi Bisnis")
    recs = pd.DataFrame([
        ["🔴 Tinggi", "Program kontrak jangka panjang", "Diskon untuk pindah dari kontrak bulanan ke 1–2 tahun", "Churn ↓ besar"],
        ["🔴 Tinggi", "Onboarding pelanggan baru", "Program loyalitas & sapaan rutin di 6–12 bulan pertama", "Retensi awal ↑"],
        ["🟠 Sedang", "Bundling layanan tambahan", "Paket Tech Support + Online Security untuk pengguna internet", "Loyalitas ↑"],
        ["🟠 Sedang", "Insentif pembayaran otomatis", "Cashback untuk beralih dari electronic check ke autodebet", "Churn ↓"],
        ["🟢 Rendah", "Evaluasi layanan fiber", "Audit kualitas & harga paket fiber optic", "Kepuasan ↑"],
        ["🟢 Rendah", "Kampanye tertarget", "Gunakan menu Prediksi Massal & Clustering untuk memilih target promo", "Biaya promo efisien"],
    ], columns=["Prioritas", "Program", "Deskripsi", "Dampak yang diharapkan"])
    st.dataframe(recs, width="stretch", hide_index=True)


# =========================================================
# CLUSTERING
# =========================================================
CLUSTER_NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CLUSTER_CAT_DEFAULT = ["Contract", "InternetService", "PaymentMethod",
                       "TechSupport", "OnlineSecurity", "PaperlessBilling"]
CLUSTER_CAT_OPTIONS = list(CATEGORICAL_FEATURES) + ["SeniorCitizen"]
ALGORITHMS = {
    "K-Means": "Data numerik + one-hot · pusat cluster = rata-rata (centroid)",
    "K-Medoids": "Data numerik + one-hot · pusat cluster = pelanggan asli (medoid)",
    "K-Modes": "Data kategorikal saja · pusat cluster = modus (nilai terbanyak)",
    "K-Prototypes": "Data campuran numerik + kategorikal · centroid + modus",
}


def cluster_sample(data: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Ambil sampel; TotalCharges kosong (tenure 0) diisi 0; SeniorCitizen jadi Yes/No."""
    df = data.sample(min(n, len(data)), random_state=seed).reset_index(drop=True).copy()
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(df["SeniorCitizen"])
    return df


def mixed_matrix(df: pd.DataFrame, cats: list) -> np.ndarray:
    """Numerik terstandardisasi + one-hot kategorikal."""
    num = StandardScaler().fit_transform(df[CLUSTER_NUM])
    if not cats:
        return num
    oh = pd.get_dummies(df[cats].astype(str)).to_numpy(dtype=float)
    return np.hstack([num, oh])


def binned_categorical(df: pd.DataFrame, cats: list) -> pd.DataFrame:
    """Untuk K-Modes: atribut numerik diubah menjadi kategori (bin)."""
    out = df[cats].astype(str).copy() if cats else pd.DataFrame(index=df.index)
    out["tenure_bin"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 100],
                               labels=["0-12", "13-24", "25-48", "49+"]).astype(str)
    out["monthly_bin"] = pd.qcut(df["MonthlyCharges"], 4,
                                 labels=["Murah", "Sedang", "Mahal", "Premium"]).astype(str)
    return out


def kmedoids(X: np.ndarray, k: int, seed: int, max_iter: int = 100):
    """K-Medoids (alternating) dengan inisialisasi k-medoids++, tanpa library tambahan."""
    rng = np.random.default_rng(seed)
    D = pairwise_distances(X)
    n = len(X)
    medoids = [int(rng.integers(n))]
    for _ in range(1, k):
        d = D[:, medoids].min(axis=1) ** 2
        p = d / d.sum() if d.sum() > 0 else np.full(n, 1 / n)
        medoids.append(int(rng.choice(n, p=p)))
    medoids = np.array(medoids)
    for _ in range(max_iter):
        labels = D[:, medoids].argmin(axis=1)
        new = medoids.copy()
        for j in range(k):
            idx = np.where(labels == j)[0]
            if len(idx):
                new[j] = idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]
        if set(new) == set(medoids):
            medoids = new
            break
        medoids = new
    labels = D[:, medoids].argmin(axis=1)
    cost = float(D[np.arange(n), medoids[labels]].sum())
    return labels, medoids, cost


@st.cache_data(show_spinner=False)
def run_cluster(algo: str, k: int, df: pd.DataFrame, cats: tuple, seed: int):
    """Jalankan satu algoritma. Return: labels, cost, info pusat cluster, detik."""
    cats = list(cats)
    start = time.time()
    center = None
    if algo == "K-Means":
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(mixed_matrix(df, cats))
        labels, cost = km.labels_, float(km.inertia_)
    elif algo == "K-Medoids":
        labels, medoids, cost = kmedoids(mixed_matrix(df, cats), k, seed)
        center = medoids.tolist()
    elif algo == "K-Modes":
        Xc = binned_categorical(df, cats)
        km = KModes(n_clusters=k, init="Huang", n_init=5, random_state=seed).fit(Xc.to_numpy())
        labels, cost = km.labels_, float(km.cost_)
        center = pd.DataFrame(km.cluster_centroids_, columns=Xc.columns).to_dict("records")
    else:  # K-Prototypes
        num = StandardScaler().fit_transform(df[CLUSTER_NUM])
        cat_part = (df[cats].astype(str).to_numpy() if cats
                    else binned_categorical(df, [])[["tenure_bin"]].to_numpy())
        X = np.hstack([num, cat_part]).astype(object)
        cat_idx = list(range(num.shape[1], X.shape[1]))
        kp = KPrototypes(n_clusters=k, init="Cao", n_init=3, random_state=seed).fit(X, categorical=cat_idx)
        labels, cost = kp.labels_, float(kp.cost_)
    return np.asarray(labels, dtype=int), cost, center, time.time() - start


def safe_silhouette(df: pd.DataFrame, cats: list, labels: np.ndarray) -> float:
    if len(set(labels)) < 2:
        return float("nan")
    X = mixed_matrix(df, cats)
    return float(silhouette_score(X, labels, sample_size=min(1500, len(X)), random_state=SEED))


def cluster_titles(rates: pd.Series) -> dict:
    """Label cluster berdasarkan churn rate."""
    order = rates.sort_values(ascending=False).index.tolist()
    titles = {}
    for pos, c in enumerate(order):
        if pos == 0:
            titles[c] = "🔴 Risiko churn tertinggi"
        elif pos == len(order) - 1:
            titles[c] = "🟢 Paling loyal"
        else:
            titles[c] = "🟠 Risiko menengah"
    return titles


def page_cluster(data):
    html("## 🧩 Clustering Pelanggan")
    st.write("Clustering mengelompokkan pelanggan yang profilnya mirip ke dalam beberapa **cluster**. "
             "Kolom `Churn` **tidak dipakai** saat clustering, tapi hanya untuk membaca risiko tiap cluster setelahnya.")
    if data is None:
        st.warning("⚠️ Dataset dibutuhkan untuk clustering.")
        return

    with st.expander("⚙️ Pengaturan clustering", expanded=True):
        a, b = st.columns([1.2, 1])
        algo = a.radio("Algoritma", list(ALGORITHMS.keys()), horizontal=True)
        a.caption(f"ℹ️ {ALGORITHMS[algo]}")
        k = b.slider("Jumlah cluster (k)", 2, 8, 4)
        c, d = st.columns([2, 1])
        cats = c.multiselect("Atribut kategorikal yang dipakai", CLUSTER_CAT_OPTIONS, default=CLUSTER_CAT_DEFAULT)
        hi = min(4000, len(data), 3000 if algo == "K-Medoids" else 4000)
        lo = min(500, hi)
        if hi - lo < 100:
            n = hi
            d.caption(f"👥 Memakai seluruh {n} pelanggan")
        else:
            n = d.slider("Jumlah sampel pelanggan", lo, hi, min(2000, hi), 100, key=f"clu_n_{hi}",
                         help="Sampel dipakai agar proses cepat. K-Medoids dibatasi 3000 karena "
                              "menghitung jarak antar semua pasangan pelanggan.")
        seed = d.number_input("Seed", 0, 9999, SEED)
        st.caption(f"🔢 Atribut numerik selalu dipakai (pada K-Modes diubah dulu menjadi kategori): "
                   f"{', '.join(CLUSTER_NUM)}")

    df = cluster_sample(data, n, int(seed))
    with st.spinner(f"Membentuk {k} cluster dengan {algo}..."):
        labels, cost, center, secs = run_cluster(algo, k, df, tuple(cats), int(seed))
    sil = safe_silhouette(df, cats, labels)

    df["Cluster"] = [f"Cluster {i + 1}" for i in labels]
    prof = df.groupby("Cluster").agg(Jumlah=("Churn", "size"), ChurnRate=("Churn", "mean"),
                                     Tenure=("tenure", "mean"), Tagihan=("MonthlyCharges", "mean"),
                                     Total=("TotalCharges", "mean"))
    titles = cluster_titles(prof["ChurnRate"])
    color_map = {f"Cluster {i + 1}": CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(k)}

    m = st.columns(4)
    m[0].metric("Algoritma", algo)
    m[1].metric("Silhouette score", f"{sil:.3f}")
    m[2].metric("Cost", f"{cost:,.0f}")
    m[3].metric("Waktu proses", f"{secs:.2f} detik")
    st.caption("Silhouette score (−1 sampai 1): makin tinggi, makin jelas pemisahan antar cluster. Nilainya dihitung "
               "di ruang yang sama untuk semua algoritma agar bisa dibandingkan. Cost adalah fungsi objektif "
               "masing-masing algoritma (makin kecil makin rapat).")

    html("### 📇 Ringkasan Tiap Cluster")
    cols = st.columns(min(k, 4))
    for i, (cl, r) in enumerate(prof.sort_values("ChurnRate", ascending=False).iterrows()):
        mode_txt = " · ".join(str(df.loc[df["Cluster"] == cl, c].mode().iat[0]) for c in cats[:3])
        cols[i % len(cols)].markdown(
            stat_card(f"{cl} · {titles[cl]}", f"{r['ChurnRate']:.0%} churn",
                      f"👥 {int(r['Jumlah'])} pelanggan ({r['Jumlah'] / len(df):.0%})<br>"
                      f"⏳ {r['Tenure']:.0f} bulan · 💵 ${r['Tagihan']:.0f}/bulan"
                      + (f"<br>🏷️ {mode_txt}" if mode_txt else ""),
                      alert=titles[cl].startswith("🔴"))
            + meter("Churn rate", r["ChurnRate"]),
            unsafe_allow_html=True)

    a, b = st.columns([1.3, 1])
    with a:
        coords = PCA(n_components=2, random_state=SEED).fit_transform(mixed_matrix(df, cats))
        viz = df.assign(PC1=coords[:, 0], PC2=coords[:, 1],
                        Status=df["Churn"].map({0: "Bertahan", 1: "Churn"}))
        fig = px.scatter(viz, x="PC1", y="PC2", color="Cluster", symbol="Status",
                         color_discrete_map=color_map, symbol_map={"Bertahan": "circle", "Churn": "x"},
                         hover_data=["tenure", "MonthlyCharges", "Contract"],
                         category_orders={"Cluster": sorted(color_map)},
                         title="🗺️ Peta Cluster (PCA 2 dimensi)")
        fig.update_traces(marker=dict(size=7, opacity=0.75))
        if algo == "K-Medoids" and center:
            fig.add_scatter(x=coords[center, 0], y=coords[center, 1], mode="markers", name="⭐ Medoid",
                            marker=dict(symbol="star", size=20, color="#FFFFFF", line=dict(color=HEAD, width=2)))
        plot(fig, 460)
    with b:
        rr = prof.reset_index()
        fig = px.bar(rr, x="Cluster", y="ChurnRate", color="Cluster", text_auto=".0%",
                     color_discrete_map=color_map, title="📉 Churn Rate per Cluster")
        fig.add_hline(y=df["Churn"].mean(), line_dash="dot", line_color=TEXT, annotation_text="rata-rata")
        fig.update_traces(textfont=dict(color=TEXT), textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
        plot(fig, 460)

    a, b = st.columns(2)
    with a:
        norm = prof[["Tenure", "Tagihan", "Total", "ChurnRate"]]
        norm = (norm - norm.min()) / (norm.max() - norm.min()).replace(0, 1)
        fig = go.Figure()
        axes = ["Tenure", "Tagihan", "Total", "ChurnRate"]
        for cl, r in norm.iterrows():
            fig.add_scatterpolar(r=list(r[axes]) + [r[axes[0]]], theta=axes + [axes[0]],
                                 name=cl, fill="toself", opacity=0.5, line=dict(color=color_map[cl], width=2))
        fig.update_layout(title="🕸️ Perbandingan Profil Cluster (dinormalisasi 0–1)",
                          polar=dict(bgcolor="#FFFFFF",
                                     radialaxis=dict(visible=True, range=[0, 1], gridcolor="#F3D6CB"),
                                     angularaxis=dict(gridcolor="#F3D6CB")))
        st.plotly_chart(styled(fig, 420).update_layout(margin=dict(l=70, r=40, t=60, b=40)), width="stretch")
    with b:
        attr = st.selectbox("🧩 Komposisi cluster berdasarkan", cats or ["Contract"], key="clu_attr")
        comp = (df.groupby(["Cluster", attr]).size() / df.groupby("Cluster").size()).reset_index(name="Porsi")
        comp[attr] = comp[attr].astype(str)
        fig = px.bar(comp, x="Cluster", y="Porsi", color=attr, text_auto=".0%",
                     color_discrete_sequence=CLUSTER_COLORS, title=f"Komposisi {attr} per Cluster")
        fig.update_layout(yaxis_tickformat=".0%", barmode="stack")
        plot(fig, 420)

    html("### 📋 Profil Cluster")
    table = prof.copy()
    table.insert(0, "Keterangan", [titles[c] for c in table.index])
    for c in cats:
        table[c] = df.groupby("Cluster")[c].agg(lambda s: s.mode().iat[0])
    st.dataframe(table.round({"Tenure": 1, "Tagihan": 2, "Total": 0}), width="stretch",
                 column_config={"ChurnRate": st.column_config.ProgressColumn(
                     "Churn rate", min_value=0.0, max_value=1.0, format="%.2f")})

    if algo == "K-Medoids" and center:
        html("#### ⭐ Medoid: pelanggan paling mewakili tiap cluster")
        st.dataframe(df.iloc[center][["Cluster"] + CLUSTER_NUM + cats + ["Churn"]],
                     width="stretch", hide_index=True)
    elif algo == "K-Modes" and center:
        html("#### ⭐ Modus: nilai yang paling sering muncul di tiap cluster")
        modes = pd.DataFrame(center)
        modes.insert(0, "Cluster", [f"Cluster {i + 1}" for i in range(len(modes))])
        st.dataframe(modes, width="stretch", hide_index=True)

    html("### 📈 Menentukan Jumlah Cluster & Membandingkan Algoritma")
    a, b = st.columns(2)
    with a:
        if st.button("🔍 Hitung Elbow (k = 2–8)", width="stretch"):
            rows = []
            prog = st.progress(0.0, text="Menghitung...")
            base = df.drop(columns=["Cluster"])
            for i, kk in enumerate(range(2, 9)):
                lab, cst, _, _ = run_cluster(algo, kk, base, tuple(cats), int(seed))
                rows.append({"k": kk, "Cost": cst, "Silhouette": safe_silhouette(base, cats, lab)})
                prog.progress((i + 1) / 7, text=f"k = {kk}")
            prog.empty()
            st.session_state["elbow"] = (algo, pd.DataFrame(rows))
        if "elbow" in st.session_state and st.session_state["elbow"][0] == algo:
            edf = st.session_state["elbow"][1]
            fig = go.Figure()
            fig.add_scatter(x=edf["k"], y=edf["Cost"], mode="lines+markers", name="Cost",
                            line=dict(color=ROSE, width=3), marker=dict(size=9))
            fig.add_scatter(x=edf["k"], y=edf["Silhouette"], mode="lines+markers", name="Silhouette",
                            yaxis="y2", line=dict(color=ORANGE, width=3, dash="dot"))
            fig.update_layout(title=f"Metode Elbow & Silhouette ({algo})", xaxis_title="k",
                              yaxis=dict(title="Cost"),
                              yaxis2=dict(title="Silhouette", overlaying="y", side="right", showgrid=False))
            plot(fig, 360)
            best = int(edf.loc[edf["Silhouette"].idxmax(), "k"])
            st.caption(f"⭐ Silhouette tertinggi di k = {best}. Perhatikan juga titik 'siku' pada garis cost.")
    with b:
        if st.button("⚖️ Bandingkan 4 Algoritma", width="stretch"):
            rows = []
            base = df.drop(columns=["Cluster"])
            for al in ALGORITHMS:
                lab, cst, _, secs2 = run_cluster(al, k, base, tuple(cats), int(seed))
                rates = base.groupby(lab)["Churn"].mean()
                rows.append({"Algoritma": al, "Silhouette": safe_silhouette(base, cats, lab),
                             "Selisih churn antar cluster": rates.max() - rates.min(),
                             "Cluster terkecil": int(np.bincount(lab).min()),
                             "Waktu (detik)": secs2})
            st.session_state["compare"] = (k, pd.DataFrame(rows))
        if "compare" in st.session_state:
            tk, tdf = st.session_state["compare"]
            long = tdf.melt(id_vars="Algoritma", value_vars=["Silhouette", "Selisih churn antar cluster"],
                            var_name="Skor", value_name="Nilai")
            fig = px.bar(long, x="Algoritma", y="Nilai", color="Skor", barmode="group", text_auto=".2f",
                         color_discrete_sequence=[ROSE, ORANGE], title=f"Perbandingan Algoritma (k = {tk})")
            fig.update_traces(textangle=0, textposition="outside", cliponaxis=False, textfont=dict(color=TEXT))
            plot(fig, 360)
            st.dataframe(tdf.round(3), width="stretch", hide_index=True)
            st.caption("Selisih churn antar cluster yang besar berarti clustering berhasil memisahkan pelanggan "
                       "berisiko dan pelanggan loyal, sehingga berguna untuk menentukan target promo.")

    st.download_button("⬇️ Unduh data + label cluster", df.to_csv(index=False),
                       file_name=f"cluster_{algo.lower()}_k{k}.csv", mime="text/csv")

    with st.expander("📖 Panduan singkat 4 algoritma"):
        st.markdown(
            "| Algoritma | Jenis data | Pusat cluster | Cara mengukur jarak | Cocok dipakai saat |\n"
            "|---|---|---|---|---|\n"
            "| **K-Means** | numerik | rata-rata (centroid) | Euclidean | data numerik, cepat untuk data besar |\n"
            "| **K-Medoids** | numerik | pelanggan asli (medoid) | Euclidean | tahan outlier, pusat cluster mudah dijelaskan |\n"
            "| **K-Modes** | kategorikal | modus | jumlah atribut yang berbeda | semua atribut berupa kategori |\n"
            "| **K-Prototypes** | campuran | centroid + modus | Euclidean + γ × jumlah atribut berbeda | data campuran seperti dataset Telco |"
        )


# =========================================================
# MAIN
# =========================================================
def main():
    raw = read_raw()
    data = read_dataset()
    bundle = get_trained_models()

    html(f"""
    <div class="banner">
      <div>
        <div class="title">📈 Telco Churn Analytics</div>
        <div class="sub">Prediksi & segmentasi pelanggan telekomunikasi untuk <b>menjaga pendapatan</b>
        dan <b>menekan churn</b>, dari eksplorasi data, prediksi, evaluasi model, sampai clustering.</div>
        <span class="chip">📡 Telekomunikasi</span><span class="chip">💰 Pendapatan</span>
        <span class="chip">🔮 3 model prediksi</span><span class="chip">🧩 Clustering</span>
      </div>
      <div class="tower">{HERO_SVG}</div>
    </div>""")

    with st.sidebar:
        html(f'<div style="text-align:center;margin-top:6px">{SIDEBAR_SVG}</div>')
        html(f"<h3 style='text-align:center;margin:6px 0 10px'>Menu</h3>")
        page = st.radio("Menu", ["🏠 Beranda", "🔎 Eksplorasi Data", "🔮 Prediksi Pelanggan",
                                 "📂 Prediksi Massal", "📊 Evaluasi Model", "💡 Insight & Rekomendasi",
                                 "🧩 Clustering"],
                        label_visibility="collapsed")
        st.divider()
        html("<h3 style='margin:0 0 6px'>⚙️ Pengaturan Prediksi</h3>")
        model_name = st.selectbox("🤖 Algoritma klasifikasi", list(bundle["models"].keys()) or ["-"],
                                  help="Dipakai di menu Prediksi Pelanggan, Prediksi Massal, "
                                       "Evaluasi Model, dan Insight.")
        if model_name in MODEL_INFO:
            st.caption(f"ℹ️ {MODEL_INFO[model_name]} Sumber: {bundle['origin'].get(model_name, '-')}.")
        cutoff = st.slider("🎚️ Ambang batas prediksi churn", 0.10, 0.90, 0.50, 0.05,
                           help="Pelanggan diprediksi churn jika peluangnya ≥ ambang batas. "
                                "Semakin rendah, semakin banyak pelanggan berisiko yang terdeteksi.")
        st.divider()
        if data is not None:
            st.caption(f"👥 {len(data):,} pelanggan · 🧾 {len(ALL_FEATURES)} fitur")
        st.caption("📦 Data: [Telco Customer Churn (Kaggle)]"
                   "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn)")

    if not bundle["models"]:
        st.error("❌ Model belum bisa disiapkan. Letakkan `WA_Fn-UseC_-Telco-Customer-Churn.csv` atau "
                 "`telco_churn_model.pkl` di folder yang sama dengan `app.py`, lalu muat ulang.")
        return

    model = bundle["models"][model_name]
    if page.endswith("Beranda"):
        page_home(data)
    elif page.endswith("Eksplorasi Data"):
        page_explore(data)
    elif page.endswith("Prediksi Pelanggan"):
        page_predict(model, model_name, bundle["models"], cutoff)
    elif page.endswith("Prediksi Massal"):
        page_bulk(model, model_name, cutoff, raw)
    elif page.endswith("Evaluasi Model"):
        page_evaluation(bundle, model_name, cutoff)
    elif page.endswith("Insight & Rekomendasi"):
        page_insight(model, model_name, data)
    else:
        page_cluster(data)

    html('<div class="footer">Telco Churn Analytics · dibuat dengan Streamlit 📡💰</div>')


if __name__ == "__main__":
    main()
