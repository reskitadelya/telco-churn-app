"""app.py - titik masuk & navigasi. Jalankan: streamlit run app.py"""
import streamlit as st

from core import inject_css

st.set_page_config(
    page_title="Analisis & Prediksi Customer Churn Telco",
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
[data-testid="stHeading"] h1,
[data-testid="stMarkdownContainer"] > h1 {
    font-weight: 800 !important;
    color: #12263F !important;
    letter-spacing: -0.5px;
    margin-bottom: .6rem;
}
[data-testid="stHeading"] h1::after,
[data-testid="stMarkdownContainer"] > h1::after {
    content: "";
    display: block;
    width: 56px;
    height: 4px;
    margin-top: .55rem;
    border-radius: 4px;
    background: linear-gradient(90deg, #1F6FEB, #5AA9FF);
    animation: barGrow .8s cubic-bezier(.2, .8, .2, 1) both;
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
[data-testid="stHeading"] h2::after,
[data-testid="stMarkdownContainer"] > h2::after {
    content: "";
    display: block;
    width: 40px;
    height: 3px;
    margin-top: .45rem;
    border-radius: 3px;
    background: linear-gradient(90deg, #1F6FEB, #5AA9FF);
    animation: barGrow40 .8s cubic-bezier(.2, .8, .2, 1) both;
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

# ---------- Sidebar: identitas ----------
with st.sidebar:
    st.divider()
    st.caption("Tugas Machine Learning")
    st.caption("Kelompok 8 · Teknik Informatika")
    st.caption("Universitas Pamulang")

pg.run()
