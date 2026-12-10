import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor

from core import COLORS, get_df

# ======================================================================================
# TAMBAHAN: fungsi untuk tab "10 Masalah Kritis" (sebelum vs sesudah mitigasi)
# ======================================================================================
DROP = ["target", "Churn Label", "Churn", "Churn Value", "Customer ID", "Customer Status",
        "Churn Score", "Churn Category", "Churn Reason", "Satisfaction Score", "CLTV",
        "Country", "Quarter", "State", "City", "Zip Code", "Latitude", "Longitude", "Lat Long", "Count"]


def _siapkan(df_raw):
    df = df_raw.copy()
    if "target" not in df.columns:
        for kol in ["Churn Label", "Churn"]:
            if kol in df.columns:
                df["target"] = (df[kol].astype(str).str.strip().str.lower().isin(["yes", "1", "true"])).astype(int)
                break
        else:
            raise ValueError("Kolom target tidak ditemukan (butuh 'target', 'Churn Label', atau 'Churn').")
    X = df.drop(columns=DROP, errors="ignore").select_dtypes(include="number")
    return df, X


def _box(e, akar, diag):
    e.markdown(f"**Akar masalah:** {akar}  \n**Diagnostik (C4):** {diag}")


def _p1(e, df, X):
    y = df["target"]; med = X.median()
    a, b, c, d = train_test_split(StandardScaler().fit_transform(X.fillna(med)), y, test_size=0.2, random_state=42)
    acc0 = LogisticRegression(max_iter=1000).fit(a, c).score(b, d)
    A, B, C, D = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=1000))]).fit(A.fillna(A.median()), C)
    acc1 = pipe.score(B.fillna(A.median()), D)
    k = e.columns(2); k[0].metric("Sebelum (bocor)", f"{acc0:.4f}"); k[1].metric("Sesudah (Pipeline)", f"{acc1:.4f}")
    e.caption("Selisih bisa kecil, tetapi isolasi lewat Pipeline tetap praktik wajib.")


def _p2(e, df, X):
    s = df["Number of Referrals"]
    sk0 = s.skew(); sk1 = pd.Series(StandardScaler().fit_transform(s.to_frame()).ravel()).skew()
    lg = np.log1p(s); RobustScaler().fit_transform(lg.to_frame())
    k = e.columns(3)
    k[0].metric("Skewness awal", f"{sk0:.3f}")
    k[1].metric("Setelah StandardScaler", f"{sk1:.3f}")
    k[2].metric("Setelah log1p + Robust", f"{lg.skew():.3f}")


def _p3(e, df, X):
    dd = df.dropna(subset=["Internet Type"])
    d = df.copy(); enc = OrdinalEncoder(); m = d["Internet Type"].notna()
    d["kode"] = np.nan
    d.loc[m, "kode"] = enc.fit_transform(d.loc[m, ["Internet Type"]]).ravel()
    KNNImputer(n_neighbors=5).fit_transform(d[["kode", "Tenure in Months", "Monthly Charge"]])
    k = e.columns(3)
    k[0].metric("Baris setelah dropna", f"{len(dd):,}", f"-{len(df)-len(dd):,}")
    k[1].metric("Pergeseran rasio churn", f"{dd['target'].mean()-df['target'].mean():+.4f}")
    k[2].metric("Baris setelah imputasi", f"{len(d):,}", "100% terjaga")


def _p4(e, df, X):
    cols = ["Age", "Tenure in Months", "Monthly Charge", "Total Charges", "Total Long Distance Charges"]

    def vif(data):
        Z = data.copy(); Z["const"] = 1.0
        return pd.Series([variance_inflation_factor(Z.values, i) for i in range(data.shape[1])], index=data.columns)
    base = df[cols].dropna()
    t = pd.DataFrame({
        "Mentah": vif(base),
        "Setelah StandardScaler": vif(pd.DataFrame(StandardScaler().fit_transform(base), columns=cols)),
        "Setelah drop Total Charges": vif(base.drop(columns=["Total Charges"]))}).round(3)
    e.dataframe(t, width="stretch")
    e.caption("Penskalaan tidak mengubah VIF. Mitigasi yang benar: eliminasi fitur redundan.")


def _p5(e, df, X):
    n0 = 500; n1 = round(n0 * 10 / 90)
    d = pd.concat([df[df.target == 0].sample(n0, random_state=42),
                   df[df.target == 1].sample(n1, random_state=42)]).sample(frac=1, random_state=42)
    Xi = d[["Age", "Tenure in Months", "Monthly Charge", "Avg Monthly GB Download"]].fillna(0); y = d["target"]
    dummy = np.zeros(len(y))
    m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xi, y)
    k = e.columns(4)
    k[0].metric("Akurasi dummy", f"{accuracy_score(y, dummy)*100:.1f}%")
    k[1].metric("F1-Makro dummy", f"{f1_score(y, dummy, average='macro', zero_division=0):.4f}")
    k[2].metric("F1-Makro balanced", f"{f1_score(y, m.predict(Xi), average='macro'):.4f}")
    k[3].metric("ROC-AUC balanced", f"{roc_auc_score(y, m.predict_proba(Xi)[:, 1]):.4f}")


def _p6(e, df, X):
    cols = ["Age", "Tenure in Months", "Monthly Charge", "Total Charges", "Total Long Distance Charges"]
    Xf = df[cols].fillna(df[cols].median()); y = df["target"]
    t = pd.DataFrame({
        "Pearson": Xf.apply(lambda c: abs(stats.pearsonr(c, y)[0])),
        "Spearman": Xf.apply(lambda c: abs(stats.spearmanr(c, y)[0])),
        "Mutual Info": pd.Series(mutual_info_classif(Xf, y, random_state=42), index=cols)}).round(4)
    e.dataframe(t, width="stretch")


def _p7(e, df, X):
    d = df.dropna(subset=["Age", "Tenure in Months", "Total Charges"]).copy()
    d["customer_id_num"] = np.arange(len(d)); F = ["customer_id_num", "Age", "Tenure in Months"]
    i0 = pd.Series(DecisionTreeClassifier(random_state=42).fit(d[F], d.target).feature_importances_, index=F)
    i1 = pd.Series(DecisionTreeClassifier(random_state=42).fit(d[F[1:]], d.target).feature_importances_, index=F[1:])
    if "Customer ID" in d.columns:
        e.metric("Uniqueness Ratio 'Customer ID'", f"{d['Customer ID'].nunique()/len(d):.2f}")
    a, b = e.columns(2)
    a.write("**Sebelum (tercemar ID)**"); a.dataframe(i0.round(4).rename("importance"))
    b.write("**Sesudah (ID dibuang)**"); b.dataframe(i1.round(4).rename("importance"))


def _p8(e, df, X):
    tc = pd.concat([df["Total Charges"].dropna(), pd.Series([50000.0])]).reset_index(drop=True)
    n1 = int((np.abs(stats.zscore(tc)) > 3).sum())
    med = np.median(tc); mad = np.median(np.abs(tc - med))
    n2 = int((0.6745 * np.abs(tc - med) / mad > 3.5).sum())
    k = e.columns(2); k[0].metric("Z-Score klasik (|Z|>3)", n1); k[1].metric("Modified Z-Score (MAD)", n2)


def _p9(e, df, X):
    g = df.groupby("Internet Service")["Monthly Charge"].mean()
    f, p = stats.f_oneway(*[x["Monthly Charge"].dropna().values for _, x in df.groupby("Internet Service")])
    k = e.columns(2); k[0].metric("Mean global", f"{df['Monthly Charge'].mean():.2f}"); k[1].metric("ANOVA p-value", f"{p:.2e}")
    e.dataframe(g.round(2).rename("Mean Monthly Charge"))
    fig = px.histogram(df, x="Monthly Charge", color="Internet Service", barmode="overlay", opacity=.65,
                       nbins=40, title="Distribusi Monthly Charge per Internet Service")
    fig.add_vline(x=df["Monthly Charge"].mean(), line_dash="dash", annotation_text="mean global")
    e.plotly_chart(fig, width="stretch")


def _p10(e, df, X):
    c = "Total Extra Data Charges"
    q1, q3 = df[c].quantile(.25), df[c].quantile(.75); ub = q3 + 1.5 * (q3 - q1)
    o = df[df[c] > ub]
    k = e.columns(3)
    k[0].metric("Outlier (Tukey)", f"{len(o):,}")
    k[1].metric("Churn di outlier", f"{o['target'].mean()*100:.1f}%")
    k[2].metric("Churn populasi", f"{df['target'].mean()*100:.1f}%")
    n = len(stats.yeojohnson(df[c].values.astype(float))[0])
    e.caption(f"Setelah Yeo-Johnson, seluruh {n:,} baris tetap dipertahankan.")


MASALAH = [
    ("Kebocoran Data (Data Leakage) saat Preprocessing",
     "fit_transform sebelum split membuat statistik data uji ikut membentuk scaler.",
     "membandingkan akurasi prosedur bocor vs isolasi Pipeline.", _p1),
    ("Penskalaan Salah Sasaran pada Data Menceng Ekstrem",
     "StandardScaler terdistorsi outlier dan tidak mengubah bentuk sebaran.",
     "koefisien skewness Fisher-Pearson (|γ1| > 1).", _p2),
    ("Listwise Deletion pada Data Non-Random",
     "dropna() memotong populasi secara sistematis bila missing berkorelasi dengan fitur/target.",
     "perubahan rasio target sebelum vs sesudah operasi.", _p3),
    ("Multikolinearitas Tinggi Antarfitur Prediktor",
     "korelasi linear kuat membuat koefisien model tidak stabil.",
     "Variance Inflation Factor (VIF > 5 / > 10).", _p4),
    ("Paradoks Akurasi pada Kelas Tidak Seimbang",
     "akurasi menipu bila kelas mayoritas mendominasi.",
     "Imbalance Ratio serta akurasi vs F1-Makro / ROC-AUC.", _p5),
    ("Bias Asumsi Linearitas Korelasi Pearson",
     "Pearson hanya menangkap hubungan linear lurus.",
     "bandingkan Pearson, Spearman, dan Mutual Information.", _p6),
    ("Fitur Identitas Berkardinalitas Tinggi",
     "ID unik memberi split sempurna sehingga pohon overfitting.",
     "Uniqueness Ratio > 0.90 dan feature importance.", _p7),
    ("Masking Effect pada Deteksi Outlier Z-Score",
     "satu pencilan ekstrem menggelembungkan σ sehingga pencilan lain lolos.",
     "Z-Score klasik vs Modified Z-Score (Median/MAD).", _p8),
    ("Pengabaian Multimodalitas (Subpopulasi Tersembunyi)",
     "satu mean global menyesatkan bila ada subkelompok berbeda.",
     "histogram per subgrup dan uji ANOVA (p < 0.05).", _p9),
    ("Menghapus Outlier Valid (True Positive Signal)",
     "outlier bisa mengandung sinyal churn yang berharga.",
     "proporsi churn di kelompok outlier vs populasi.", _p10),
]


def render_masalah_kritis(df_raw):
    """Tampilkan 10 masalah kritis EDA. Panggil di dalam `with tab:` halaman EDA."""
    try:
        df, X = _siapkan(df_raw)
    except ValueError as ex:
        st.error(str(ex)); return
    st.caption("Implementasi, pembuktian, dan perbandingan evaluasi sebelum vs sesudah mitigasi.")
    for i, (judul, akar, diag, fn) in enumerate(MASALAH, 1):
        e = st.expander(f"{i}. {judul}")
        _box(e, akar, diag)
        try:
            fn(e, df, X)
        except Exception as ex:
            e.error(f"Analisis tidak dapat dijalankan: {ex}")


# ======================================================================================
# HALAMAN EDA
# ======================================================================================
df = get_df().copy()
st.title("Eksplorasi Data (EDA)")
st.caption("Pola churn pada tiap kelompok pelanggan")

# TAMBAHAN: tab ke-6 "10 Masalah Kritis"
t1, t2, t3, t4, t5, t6 = st.tabs(
    ["Target", "Kategorikal", "Numerik", "Korelasi", "Alasan Churn", "10 Masalah Kritis"]
)

with t1:
    cnt = df["Churn"].value_counts().reset_index()
    cnt.columns = ["Churn", "Jumlah"]
    a, b = st.columns(2)
    a.plotly_chart(px.pie(cnt, names="Churn", values="Jumlah", hole=0.5, color="Churn",
                          color_discrete_map=COLORS, title="Distribusi Churn"), width="stretch")
    b.dataframe(cnt.assign(Persen=(cnt["Jumlah"] / cnt["Jumlah"].sum()).map("{:.1%}".format)),
                hide_index=True, width="stretch")
    b.info("Data **tidak seimbang** (kelas churn minoritas), sehingga akurasi saja menyesatkan. "
           "Penanganannya dibahas di halaman Preprocessing (SMOTE).")

with t2:
    opts = ["Contract", "Internet Type", "Payment Method", "Offer", "Gender", "Married", "Dependents",
            "Paperless Billing", "Online Security", "Premium Tech Support", "Online Backup",
            "Streaming TV", "Unlimited Data", "Referred a Friend", "Multiple Lines"]
    col = st.selectbox("Variabel", opts)
    rate = (df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean())
            .reset_index(name="Churn Rate").sort_values("Churn Rate", ascending=False))
    a, b = st.columns(2)
    a.plotly_chart(px.bar(df.groupby([col, "Churn"]).size().reset_index(name="Jumlah"), x=col, y="Jumlah",
                          color="Churn", barmode="group", color_discrete_map=COLORS,
                          title="Jumlah pelanggan"), width="stretch")
    fig = px.bar(rate, x=col, y="Churn Rate", text=rate["Churn Rate"].map("{:.1%}".format),
                 title="Churn rate", color_discrete_sequence=["#1677FF"])
    fig.update_yaxes(tickformat=".0%")
    b.plotly_chart(fig, width="stretch")
    top, low = rate.iloc[0], rate.iloc[-1]
    st.success(f"**Insight:** churn tertinggi pada **{top[col]}** ({top['Churn Rate']:.1%}), "
               f"terendah pada **{low[col]}** ({low['Churn Rate']:.1%}).")

with t3:
    nums = ["Tenure in Months", "Monthly Charge", "Age", "Total Charges", "Avg Monthly GB Download",
            "Avg Monthly Long Distance Charges", "Number of Referrals", "Total Revenue"]
    col = st.selectbox("Variabel numerik", nums)
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x=col, color="Churn", barmode="overlay", opacity=.65, nbins=40,
                                color_discrete_map=COLORS, title=f"Distribusi {col}"), width="stretch")
    b.plotly_chart(px.box(df, x="Churn", y=col, color="Churn", color_discrete_map=COLORS,
                          title=f"Boxplot {col}"), width="stretch")
    st.dataframe(df.groupby("Churn")[col].describe().round(2), width="stretch")

with t4:
    num = df.select_dtypes("number").drop(columns=["Zip Code", "Latitude", "Longitude", "Churn Score",
                                                   "CLTV", "Satisfaction Score"], errors="ignore")
    num["Churn (1=Yes)"] = (df["Churn"] == "Yes").astype(int)
    fig = px.imshow(num.corr().round(2), text_auto=True, aspect="auto", zmin=-1, zmax=1,
                    color_continuous_scale=[[0, "#0B1F3A"], [0.5, "#F4F8FC"], [1, "#35C6F4"]], title="Matriks korelasi fitur numerik")
    fig.update_layout(height=620)
    st.plotly_chart(fig, width="stretch")
    corr = num.corr()["Churn (1=Yes)"].drop("Churn (1=Yes)").sort_values(key=abs, ascending=False)
    st.caption("Korelasi terkuat dengan churn: " + ", ".join(f"**{k}** ({v:+.2f})" for k, v in corr.head(3).items()))

with t5:
    ch = df[df["Churn"] == "Yes"]
    a = ch["Churn Category"].value_counts().reset_index()
    a.columns = ["Kategori", "Jumlah"]
    fig = px.bar(a, x="Jumlah", y="Kategori", orientation="h", title="Kategori alasan churn",
                 color_discrete_sequence=["#1677FF"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, width="stretch")
    r = ch["Churn Reason"].value_counts().head(10).reset_index()
    r.columns = ["Alasan", "Jumlah"]
    fig = px.bar(r, x="Jumlah", y="Alasan", orientation="h", title="10 alasan churn terbanyak",
                 color_discrete_sequence=["#1677FF"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
    st.plotly_chart(fig, width="stretch")
    st.caption("Kolom alasan churn hanya dipakai untuk eksplorasi, **tidak** untuk model (leakage).")

# TAMBAHAN: isi tab ke-6
with t6:
    render_masalah_kritis(df)
