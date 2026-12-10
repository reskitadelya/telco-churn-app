import streamlit as st

from core import ANGGOTA, DOSEN, card, get_art, get_df

df, art = get_df(), get_art()
churn_rate = (df["Churn"] == "Yes").mean()

# ---------------------------------------------------------------------------
# HERO BANNER (identitas mata kuliah bisa diubah di sini)
# ---------------------------------------------------------------------------
MATA_KULIAH = "Machine Learning"
KELAS = "05TPLP016"

st.markdown(f"""
<style>
.hero-churn {{
  position: relative; overflow: hidden; border-radius: 22px; padding: 30px 40px 34px;
  background: linear-gradient(120deg, #0B1F3A 0%, #1243A8 48%, #1677FF 78%, #35C6F4 100%);
  box-shadow: 0 18px 44px rgba(22, 119, 255, .28); margin-bottom: 8px;
}}
.hero-churn::before {{
  content: ""; position: absolute; right: -70px; top: -90px; width: 330px; height: 330px;
  border-radius: 50%; border: 38px solid rgba(255, 255, 255, .09);
}}
.hero-churn::after {{
  content: ""; position: absolute; right: 120px; bottom: -110px; width: 220px; height: 220px;
  border-radius: 50%; background: rgba(53, 198, 244, .22);
}}
.hero-churn > * {{ position: relative; z-index: 1; }}
.hero-meta {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 22px; }}
.hero-pill {{
  background: rgba(255, 255, 255, .14); border: 1px solid rgba(255, 255, 255, .28);
  color: #fff; padding: 5px 14px; border-radius: 999px; font-size: .82rem; font-weight: 600;
}}
.hero-title {{
  color: #fff; font-weight: 800; font-size: 2.55rem; line-height: 1.15;
  letter-spacing: -.01em; margin: 0 0 12px; max-width: 760px;
}}
.hero-sub {{ color: rgba(255, 255, 255, .88); font-size: 1.02rem; line-height: 1.55; max-width: 720px; margin: 0 0 18px; }}
.hero-tech {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.hero-tech span {{
  background: rgba(11, 31, 58, .55); color: #BFE9FB; padding: 4px 12px;
  border-radius: 8px; font-size: .8rem; font-weight: 600;
}}
@media (max-width: 640px) {{ .hero-churn {{ padding: 22px 22px 26px; }} .hero-title {{ font-size: 1.8rem; }} }}
</style>
<div class="hero-churn">
<div class="hero-meta">
<span class="hero-pill">Mata Kuliah: {MATA_KULIAH}</span>
<span class="hero-pill">Kelas {KELAS}</span>
<span class="hero-pill">Kelompok 8</span>
</div>
<div class="hero-title">Prediksi Customer Churn Telco</div>
<div class="hero-sub">Eksplorasi data, 10 masalah kritis EDA, PCA, dan perbandingan lima algoritma pada dataset
Telco Customer Churn: pelanggan bertahan vs berhenti berlangganan.</div>
<div class="hero-tech"><span>Python</span><span>scikit-learn</span><span>SMOTE</span><span>PCA</span><span>Streamlit</span></div>
</div>
""", unsafe_allow_html=True)
st.caption("Implementasi Machine Learning berbasis web dengan Streamlit")
st.markdown(
    "Website ini menyajikan seluruh tahapan proyek analisis dan prediksi pelanggan yang "
    "berpotensi berhenti berlangganan (*customer churn*) menggunakan dataset *Telco Customer "
    "Churn*. Proses yang ditampilkan meliputi :blue[pengenalan data], :blue[eksplorasi data], "
    ":orange[preprocessing], :orange[reduksi dimensi menggunakan PCA], serta perbandingan "
    "performa :green[lima algoritma klasifikasi]. Selain menampilkan hasil analisis dan evaluasi "
    "model, website ini juga dilengkapi **fitur prediksi langsung** yang memungkinkan pengguna "
    "memasukkan data pelanggan untuk mengetahui potensi *churn*. Dengan tampilan yang terstruktur "
    "dan interaktif, website ini memberikan gambaran penerapan *machine learning* dalam "
    "menganalisis dan memprediksi *customer churn*."
)
st.subheader("**TUJUAN WEBSSITE**")
st.markdown(
    f"- **Analisis:** mengidentifikasi faktor yang paling memengaruhi keputusan pelanggan untuk berhenti, "
    f"melalui eksplorasi data dan 10 masalah kritis EDA.\n"
    f"- **Prediksi:** membangun model yang andal meski hanya **{churn_rate:.1%}** pelanggan yang churn.\n"
    f"- **Penerapan:** menyediakan alat prediksi untuk satu pelanggan maupun banyak pelanggan sekaligus (CSV), "
    f"serta kalkulator untung-rugi untuk keputusan retensi.")


best = art["best_model"] if art else "-"
auc = f"{art['results'][best]['tuned']['roc_auc']:.3f}" if art else "-"
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah pelanggan", f"{len(df):,}")
c2.metric("Churn rate", f"{churn_rate:.1%}")
c3.metric("Model terbaik (F1)", best)
c4.metric("ROC-AUC model terbaik", auc)

st.divider()

# ---------------------------------------------------------------------------
# CARA KERJA WEBSITE (dilengkapi menjadi 8 tahap, ditata 4 kolom x 2 baris)
# ---------------------------------------------------------------------------
st.subheader("CARA KERJA WEBSITE")
n_cols = art["prep_info"]["n_cols_total"] if art else df.shape[1] - 1
pca_text = "Reduksi dimensi dengan PCA."
if art:
    p = art["pca_info"]
    pca_text = (f"{p['n_features']} fitur dipadatkan menjadi {p['k']} komponen "
                f"(selisih F1 vs tanpa PCA: {p['delta_f1_best']:+.3f}).")

steps = [
    ("1. Dataset",
     f"Profil data Telco: {len(df):,} baris, {n_cols} kolom, klasifikasi biner (churn Yes/No)."),
    ("2. EDA",
     "Pola churn tiap kelompok pelanggan dan 10 masalah kritis EDA beserta mitigasinya."),
    ("3. Preprocessing",
     "Menangani data hilang, data leakage, ketidakseimbangan kelas (SMOTE), dan encoding."),
    ("4. Reduksi PCA", pca_text),
    ("5. Modelling & Evaluasi",
     f"Lima algoritma dibandingkan dan di-tuning. Model terbaik: {best} (ROC-AUC {auc})."),
    ("6. Prediksi",
     "Coba model untuk satu pelanggan atau banyak pelanggan sekaligus dari file CSV."),
    ("7. Kalkulator Untung-Rugi",
     "Menghitung dampak finansial dari keputusan retensi berdasarkan hasil prediksi."),
    ("8. Kesimpulan & Saran",
     "Temuan utama, keterbatasan, dan saran pengembangan lanjutan."),
]
for i in range(0, len(steps), 4):
    cols = st.columns(4)
    for col, (t, b) in zip(cols, steps[i:i + 4]):
        col.markdown(card(t, b), unsafe_allow_html=True)

st.markdown("**Mulai dari sini**")
l1, l2, l3 = st.columns(3)
l1.page_link("views/eda.py", label="Jelajahi data", icon=":material/bar_chart:")
l2.page_link("views/modelling.py", label="Lihat hasil model", icon=":material/model_training:")
l3.page_link("views/prediksi_satu.py", label="Coba prediksi", icon=":material/person_search:")

st.divider()
st.subheader("Anggota Kelompok 8")
cols = st.columns(3)
for col, (nama, nim) in zip(cols, ANGGOTA):
    col.markdown(card(nama, "", f"NIM {nim}"), unsafe_allow_html=True)
st.markdown(f"Dosen pengampu: **{DOSEN}**")
st.caption("Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Pamulang")

with st.expander("Mengapa memprediksi churn penting?"):
    st.markdown(
    f"- **Mempertahankan pelanggan** umumnya lebih efisien dibandingkan terus mencari pelanggan baru, sehingga prediksi *churn* dapat membantu mengurangi potensi kerugian.\n"
    f"- **Prediksi lebih awal** memungkinkan tim retensi mengidentifikasi pelanggan berisiko dan memberikan penawaran atau strategi yang lebih tepat sasaran.\n"
    f"- **Data churn tidak seimbang**, dengan pelanggan yang berhenti berlangganan hanya sekitar **{churn_rate:.1%}**. Oleh karena itu, performa model tidak cukup dinilai dari akurasi, tetapi juga menggunakan **Recall, F1-Score, dan ROC-AUC** untuk memberikan evaluasi yang lebih menyeluruh."
)
