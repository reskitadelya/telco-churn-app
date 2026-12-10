"""app.py - titik masuk & navigasi. Jalankan: streamlit run app.py"""
import html

import streamlit as st

from core import inject_css

st.set_page_config(
    page_title="Prediksi Customer Churn Telco",
    layout="centered",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Tugas Machine Learning - Kelompok 8 - Teknik Informatika, Universitas Pamulang",
    },
)
inject_css()

# ---------- Tambahan gaya (melengkapi inject_css dari core.py) ----------
st.markdown(
    """
<style>
/* Sidebar: teks terang di atas latar gelap (warna latar diatur di .streamlit/config.toml) */
section[data-testid="stSidebar"] * { color: #E6EEF8 !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
    border-radius: 10px;
    margin: 2px 6px;
    transition: background .15s ease;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
    background: rgba(255, 255, 255, .08);
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
    background: rgba(90, 169, 255, .22);
    font-weight: 600;
}

/* ===== Judul halaman: tebal navy + garis aksen biru (seperti "Tentang Dataset") ===== */
/* Judul halaman = banner gradien biru (sama gayanya dengan banner Beranda) */
[data-testid="stHeading"] h1,
[data-testid="stMarkdownContainer"] > h1 {
    position: relative;
    overflow: hidden;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
    padding: 1.3rem 1.6rem !important;
    margin: 0 0 1.2rem 0 !important;
    border-radius: 18px;
    background: linear-gradient(120deg, #0A2A6B 0%, #1F6FEB 55%, #3FA0FF 100%);
    background-size: 200% 200%;
    box-shadow: 0 10px 28px rgba(31, 111, 235, .28);
    animation: shiftGradient 10s ease-in-out infinite;
    text-align: center;
}
[data-testid="stHeading"] h1,
[data-testid="stHeading"] h1 *,
[data-testid="stMarkdownContainer"] > h1,
[data-testid="stMarkdownContainer"] > h1 * {
    color: #FFFFFF !important;
}
/* Hiasan lingkaran transparan di sisi kanan banner */
[data-testid="stHeading"] h1::before,
[data-testid="stMarkdownContainer"] > h1::before {
    content: "";
    position: absolute;
    right: -50px;
    top: -60px;
    width: 220px;
    height: 220px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(255,255,255,.28), rgba(255,255,255,0) 70%);
    pointer-events: none;
}
[data-testid="stHeading"] h1::after,
[data-testid="stMarkdownContainer"] > h1::after {
    content: none;
}

/* ===== Banner judul otomatis (dibuat dari app.py untuk semua halaman) ===== */
.page-banner {
    position: relative;
    overflow: hidden;
    padding: 1.5rem 1.7rem 1.6rem;
    border-radius: 18px;
    background: linear-gradient(120deg, #0A2A6B 0%, #1F6FEB 55%, #3FA0FF 100%);
    background-size: 200% 200%;
    box-shadow: 0 10px 28px rgba(31, 111, 235, .28);
    animation: shiftGradient 10s ease-in-out infinite;
    margin-bottom: 1rem;
    text-align: center;
}
.page-banner::before {
    content: "";
    position: absolute;
    right: -50px;
    top: -60px;
    width: 230px;
    height: 230px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(255,255,255,.28), rgba(255,255,255,0) 70%);
    pointer-events: none;
}
.page-banner .pb-chip {
    display: inline-block;
    padding: .2rem .9rem;
    margin-bottom: .6rem;
    font-size: .78rem;
    font-weight: 600;
    letter-spacing: .4px;
    color: #E6EEF8;
    border: 1px solid rgba(255,255,255,.45);
    border-radius: 999px;
    background: rgba(255,255,255,.12);
}
.page-banner .pb-title {
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    line-height: 1.15;
    color: #FFFFFF;
    margin: 0 auto;
}
.page-banner .pb-sub {
    margin: .5rem auto 0;
    max-width: 680px;
    font-size: .96rem;
    line-height: 1.5;
    color: rgba(255, 255, 255, 0.9);
}

/* Sembunyikan judul & st.caption bawaan halaman yang tepat di bawah banner (agar tidak dobel) */
[data-testid="stElementContainer"]:has(.page-banner) + [data-testid="stElementContainer"]:has(h1):not(:has(p)) {
    display: none;
}
[data-testid="stElementContainer"]:has(.page-banner) + [data-testid="stElementContainer"]:has(h1):not(:has(p)) + [data-testid="stElementContainer"]:has([data-testid="stCaptionContainer"]),
[data-testid="stElementContainer"]:has(.page-banner) + [data-testid="stElementContainer"]:has([data-testid="stCaptionContainer"]) {
    display: none;
}

/* Sub-judul (Kamus Data, Tujuan Website, dst.): tebal navy + garis biru pendek.
   Mencakup st.header / st.subheader maupun st.markdown("## ...") */
[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3,
[data-testid="stMarkdownContainer"] > h2,
[data-testid="stMarkdownContainer"] > h3 {
    font-weight: 700 !important;
    color: #12263F !important;
    text-transform: none !important;
    letter-spacing: -0.2px;
}
/* Sub-judul h2 = strip latar biru muda dengan aksen biru di kiri */
[data-testid="stHeading"] h2,
[data-testid="stMarkdownContainer"] > h2 {
    background: linear-gradient(90deg, #E3EEFF 0%, #F5F9FF 100%);
    border-left: 5px solid #1F6FEB;
    border-radius: 12px;
    padding: .65rem 1rem !important;
    margin-top: 1.6rem !important;
    line-height: 1.25;
}
[data-testid="stHeading"] h2::after,
[data-testid="stMarkdownContainer"] > h2::after {
    content: none;
}
[data-testid="stHeading"] h3::after,
[data-testid="stMarkdownContainer"] > h3::after {
    content: "";
    display: block;
    width: 28px;
    height: 3px;
    margin-top: .35rem;
    border-radius: 3px;
    background: #5AA9FF;
}
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; }

/* ===== Animasi ===== */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: none; }
}
@keyframes barGrow {
    from { width: 0; }
    to   { width: 56px; }
}
@keyframes shiftGradient {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes barGrow40 {
    from { width: 0; }
    to   { width: 40px; }
}
@keyframes popIn {
    from { opacity: 0; transform: scale(.96); }
    to   { opacity: 1; transform: none; }
}

/* Setiap blok konten muncul bertahap saat halaman dibuka */
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"] {
    animation: fadeUp .55s cubic-bezier(.2, .8, .2, 1) both;
}
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:nth-child(1) { animation-delay: .02s; }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:nth-child(2) { animation-delay: .08s; }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:nth-child(3) { animation-delay: .14s; }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:nth-child(4) { animation-delay: .20s; }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:nth-child(5) { animation-delay: .26s; }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:nth-child(6) { animation-delay: .32s; }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:nth-child(n+7) { animation-delay: .38s; }

/* Kartu metrik: muncul bergantian + terangkat saat disorot */
div[data-testid="stMetric"] {
    animation: popIn .5s ease both;
    transition: transform .2s ease, box-shadow .2s ease;
}
div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"] { animation-delay: .08s; }
div[data-testid="stColumn"]:nth-child(3) div[data-testid="stMetric"] { animation-delay: .16s; }
div[data-testid="stColumn"]:nth-child(4) div[data-testid="stMetric"] { animation-delay: .24s; }
div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 24px rgba(15, 42, 74, .14);
}

/* Grafik & tabel: sedikit terangkat saat disorot */
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
    transition: box-shadow .2s ease;
}
div[data-testid="stPlotlyChart"]:hover, div[data-testid="stDataFrame"]:hover {
    box-shadow: 0 6px 20px rgba(15, 42, 74, .10);
}

/* Hormati pengguna yang mematikan animasi di perangkatnya */
@media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
}

/* Tombol */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    padding: .55rem 1.2rem;
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(31, 111, 235, .28);
}
.stButton > button:active, .stDownloadButton > button:active {
    transform: translateY(0);
}

/* Tab, expander, dataframe */
button[data-baseweb="tab"] { font-weight: 600; }
div[data-testid="stExpander"] { border-radius: 12px; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* Rapikan elemen bawaan */
footer { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- Navigasi ----------
pages = {
    "Pengantar": [
        st.Page("views/beranda.py", title="Beranda", icon=":material/home:", default=True),
        st.Page("views/dataset.py", title="Tentang Dataset", icon=":material/database:"),
        st.Page("views/eda.py", title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page("views/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
        st.Page("views/pca.py", title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:"),
        st.Page("views/modelling.py", title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page("views/prediksi_satu.py", title="Prediksi Satu Pelanggan", icon=":material/person_search:"),
        st.Page("views/prediksi_massal.py", title="Prediksi Massal (CSV)", icon=":material/description:"),
        st.Page("views/roi.py", title="Kalkulator Untung-Rugi", icon=":material/paid:"),
        st.Page("views/kesimpulan.py", title="Kesimpulan & Saran", icon=":material/task_alt:"),
    ],
}

pg = st.navigation(pages)

# ---------- Banner judul otomatis untuk setiap halaman ----------
# Dibuat dari nama halaman di st.Page, sehingga seragam di semua halaman.
_group_of = {p.title: grup for grup, daftar in pages.items() for p in daftar}
_sub_of = {
    "Tentang Dataset": "IBM Telco Customer Churn - data pelanggan telekomunikasi di California, Amerika Serikat",
    "Eksplorasi Data (EDA)": "Analisis pola churn berdasarkan demografi, layanan, dan kontrak pelanggan",
    "Preprocessing": "Pembersihan data, penanganan missing value, encoding, dan penyeimbangan kelas (SMOTE)",
    "Reduksi Dimensi (PCA)": "Pemadatan dimensi fitur menggunakan Principal Component Analysis",
    "Modelling & Evaluasi": "Pelatihan, tuning hyperparameter, dan perbandingan performa lima algoritma klasifikasi",
    "Prediksi Satu Pelanggan": "Simulasi prediksi risiko churn untuk satu profil pelanggan secara langsung",
    "Prediksi Massal (CSV)": "Unggah file CSV untuk memprediksi risiko churn banyak pelanggan sekaligus",
    "Kalkulator Untung-Rugi": "Simulasi dampak finansial dan ROI dari strategi retensi pelanggan",
    "Kesimpulan & Saran": "Ringkasan temuan utama, keterbatasan model, dan rekomendasi bisnis",
}

if pg.title != "Beranda":
    sub_text = _sub_of.get(pg.title, "")
    sub_html = f'<div class="pb-sub">{html.escape(sub_text)}</div>' if sub_text else ""
    st.markdown(
        f"""
<div class="page-banner">
  <span class="pb-chip">{html.escape(_group_of.get(pg.title, ""))}</span>
  <div class="pb-title">{html.escape(pg.title)}</div>
  {sub_html}
</div>
""",
        unsafe_allow_html=True,
    )

# ---------- Sidebar: identitas ----------
with st.sidebar:
    st.divider()
    st.markdown("**Telco Churn Analytics**")
    st.caption("Tugas Machine Learning")
    st.caption("Kelompok 8 · Teknik Informatika")
    st.caption("Universitas Pamulang")

pg.run()
