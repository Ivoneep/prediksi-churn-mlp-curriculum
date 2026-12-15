import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

# Konfigurasi halaman utama
st.set_page_config(
    page_title="Prediksi Customer Churn - MLP & Curriculum Learning",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sedikit penyesuaian CSS agar tampilan lebih rapi dan bersih ala dashboard riset
st.markdown("""
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1 {
        font-size: 1.85rem !important;
        font-weight: 700 !important;
        margin-bottom: 0.2rem !important;
    }
    h3 {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
    }
    </style>
""", unsafe_allow_html=True)


# Definisi arsitektur MLP (harus identik dengan model saat training)
class ChurnMLP(nn.Module):
    def __init__(self, input_dim):
        super(ChurnMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def load_assets():
    feature_columns = joblib.load("feature_columns.pkl")
    scaler = joblib.load("scaler.pkl")
    model = ChurnMLP(len(feature_columns))
    model.load_state_dict(torch.load("model_mlp_curriculum.pth", map_location=torch.device("cpu")))
    model.eval()
    return model, scaler, feature_columns


model, scaler, feature_columns = load_assets()

# Sidebar: Ringkasan metodologi dan parameter penelitian
with st.sidebar:
    st.header("Spesifikasi Penelitian")
    st.write(
        "Aplikasi simulasi prediksi *customer churn* pada layanan telekomunikasi "
        "menggunakan arsitektur *Multilayer Perceptron* (MLP) dan strategi *Curriculum Learning*."
    )

    st.divider()
    st.subheader("Arsitektur Model")
    st.markdown("""
- **Struktur Jaringan:** Input (30) - Hidden (64) - Hidden (32) - Output (1)
- **Fungsi Aktivasi:** ReLU dengan Dropout 0.2
- **Loss Function:** BCEWithLogitsLoss
- **Penyeimbangan Data:** SMOTE (8.262 sampel latih)
    """)

    st.subheader("Konfigurasi Curriculum Learning")
    st.markdown("""
- **Scoring Function:** Binary Cross-Entropy Loss dari model dasar (*easy-to-hard*).
- **Pacing Function:** Linear Pacing, dimulai dari 30% data termudah pada *epoch* ke-1 hingga 100% data pada *epoch* ke-35.
- **Ringkasan Evaluasi:** Validation Loss turun dari `0.5156` menjadi `0.4710` dengan ROC-AUC `0.8326`.
    """)

# Header utama aplikasi
st.title("Sistem Prediksi Customer Churn Telekomunikasi")
st.caption("Model Klasifikasi Multilayer Perceptron (MLP) dengan Optimasi Curriculum Learning")

tab1, tab2, tab3 = st.tabs([
    "Simulasi Prediksi",
    "Evaluasi Model",
    "Metodologi Curriculum Learning"
])

# ==========================================
# TAB 1: SIMULASI PREDIKSI PELANGGAN
# ==========================================
with tab1:
    st.subheader("1. Pilihan Skenario Data")
    st.write("Gunakan tombol skenario di bawah untuk mengisi profil pelanggan secara otomatis, atau ubah parameter secara manual.")

    if "preset" not in st.session_state:
        st.session_state.preset = "churn"

    col_p1, col_p2, _ = st.columns([1, 1, 2.5])
    with col_p1:
        if st.button("Skenario: Risiko Tinggi (Churn)", use_container_width=True):
            st.session_state.preset = "churn"
    with col_p2:
        if st.button("Skenario: Pelanggan Bertahan (Loyal)", use_container_width=True):
            st.session_state.preset = "loyal"

    is_churn_preset = (st.session_state.preset == "churn")

    st.divider()
    st.subheader("2. Input Profil dan Layanan Pelanggan")

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.markdown("**Data Demografis & Durasi**")
        gender = st.selectbox("Jenis Kelamin", ["Female", "Male"], index=0)
        senior = st.selectbox("Kategori Lansia (Senior Citizen)", ["Tidak (0)", "Ya (1)"], index=0)
        partner = st.selectbox("Status Pasangan (Partner)", ["No", "Yes"], index=0 if is_churn_preset else 1)
        dependents = st.selectbox("Tanggungan Keluarga (Dependents)", ["No", "Yes"], index=0 if is_churn_preset else 1)
        tenure = st.slider("Lama Berlangganan / Tenure (Bulan)", 0, 72, 2 if is_churn_preset else 60)

    with c2:
        st.markdown("**Informasi Kontrak & Tagihan**")
        contract = st.selectbox(
            "Jenis Kontrak",
            ["Month-to-month", "One year", "Two year"],
            index=0 if is_churn_preset else 2
        )
        paperless = st.selectbox("Tagihan Tanpa Kertas (Paperless)", ["Yes", "No"], index=0 if is_churn_preset else 1)
        payment = st.selectbox(
            "Metode Pembayaran",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            index=0 if is_churn_preset else 3
        )
        monthly_charges = st.number_input(
            "Tagihan Bulanan ($)",
            min_value=0.0,
            max_value=200.0,
            value=85.0 if is_churn_preset else 55.0
        )
        total_charges = st.number_input(
            "Akumulasi Total Tagihan ($)",
            min_value=0.0,
            max_value=10000.0,
            value=float(tenure * monthly_charges)
        )

    with c3:
        st.markdown("**Layanan Telekomunikasi Aktif**")
        internet_service = st.selectbox(
            "Jenis Layanan Internet",
            ["Fiber optic", "DSL", "No"],
            index=0 if is_churn_preset else 1
        )
        phone_service = st.selectbox("Layanan Telepon Dasar", ["Yes", "No"], index=0)
        multiple_lines = st.selectbox("Saluran Ganda (Multiple Lines)", ["No", "Yes", "No phone service"], index=0)
        online_security = st.selectbox("Keamanan Daring (Online Security)", ["No", "Yes", "No internet service"], index=0 if is_churn_preset else 1)
        online_backup = st.selectbox("Cadangan Daring (Online Backup)", ["No", "Yes", "No internet service"], index=0 if is_churn_preset else 1)
        device_protection = st.selectbox("Perlindungan Perangkat", ["No", "Yes", "No internet service"], index=0 if is_churn_preset else 1)
        tech_support = st.selectbox("Dukungan Teknis (Tech Support)", ["No", "Yes", "No internet service"], index=0 if is_churn_preset else 1)
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], index=0)
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], index=0)

    st.divider()

    if st.button("Hitung Probabilitas Churn", use_container_width=True, type="primary"):
        raw_input = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": 1 if "Ya" in senior else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        input_encoded = pd.get_dummies(raw_input)
        input_aligned = input_encoded.reindex(columns=feature_columns, fill_value=0)
        num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        input_aligned[num_cols] = scaler.transform(input_aligned[num_cols])

        input_tensor = torch.tensor(input_aligned.values.astype(np.float32))
        with torch.no_grad():
            logit = model(input_tensor)
            prob_churn = torch.sigmoid(logit).item()

        persentase = prob_churn * 100
        margin_kepastian = abs(prob_churn - 0.5) * 2
        if margin_kepastian >= 0.6:
            kategori_sampel = "Mudah (pola jelas, jauh dari batas keputusan)"
        elif margin_kepastian >= 0.25:
            kategori_sampel = "Menengah (pola moderat)"
        else:
            kategori_sampel = "Sulit / Ambigu (berada dekat batas keputusan)"

        st.subheader("Hasil Prediksi")
        res_col1, res_col2 = st.columns([1.2, 1], gap="large")

        with res_col1:
            if prob_churn >= 0.5:
                st.error("Status Prediksi: Berisiko Berhenti Berlangganan (Churn)")
            else:
                st.success("Status Prediksi: Pelanggan Bertahan (Loyal)")

            st.metric(
                label="Probabilitas Churn",
                value=f"{persentase:.2f}%",
                delta=f"{persentase - 50:.2f}% terhadap ambang batas 50%",
                delta_color="inverse"
            )
            st.progress(min(max(prob_churn, 0.0), 1.0))

        with res_col2:
            with st.container(border=True):
                st.markdown("**Analisis Posisi Sampel**")
                st.write(f"- **Kategori Pola:** {kategori_sampel}")
                st.write(f"- **Margin Kepastian:** `{margin_kepastian:.2f}` (skala 0.00 – 1.00)")
                st.divider()
                st.markdown("**Tindak Lanjut yang Disarankan**")
                if prob_churn >= 0.5:
                    st.write(
                        "Pelanggan memiliki kecenderungan berhenti berlangganan. "
                        "Pertimbangkan penawaran kontrak jangka panjang (1–2 tahun), "
                        "penyesuaian tarif bulanan, atau paket layanan tambahan."
                    )
                else:
                    st.write(
                        "Pelanggan berada pada kategori retensi stabil. "
                        "Pertahankan kualitas layanan saat ini dan tawarkan program loyalitas berkala."
                    )

# ==========================================
# TAB 2: PERBANDINGAN PERFORMA MODEL
# ==========================================
with tab2:
    st.subheader("Evaluasi Komparatif: MLP Standar vs MLP + Curriculum Learning")
    st.write(
        "Pengujian dilakukan pada 1.405 sampel data uji (*test set*) dengan arsitektur jaringan "
        "dan konfigurasi *hyperparameter* yang sama untuk melihat dampak penerapan urutan belajar."
    )

    df_metrics = pd.DataFrame({
        "Metrik Evaluasi": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        "MLP Standar": [0.7566, 0.5292, 0.7312, 0.6140, 0.8207],
        "MLP + Curriculum Learning": [0.7701, 0.5518, 0.7016, 0.6178, 0.8326],
        "Selisih": ["+0.0135 (+1.35%)", "+0.0226 (+2.26%)", "-0.0296 (-2.96%)", "+0.0038 (+0.38%)", "+0.0119 (+1.19%)"]
    })

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", "77.01%", "+1.35%")
    m2.metric("Precision", "55.18%", "+2.26%")
    m3.metric("ROC-AUC", "0.8326", "+0.0119")
    m4.metric("Final Validation Loss", "0.4710", "-0.0446", delta_color="inverse")

    st.divider()
    col_t1, col_t2 = st.columns([1.1, 1], gap="large")
    with col_t1:
        st.markdown("**Tabel Perbandingan Metrik**")
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

    with col_t2:
        st.markdown("**Grafik Perbandingan Skor**")
        chart_df = df_metrics.set_index("Metrik Evaluasi")[["MLP Standar", "MLP + Curriculum Learning"]]
        st.bar_chart(chart_df, barmode="group")

    with st.container(border=True):
        st.markdown("**Ringkasan Hasil Pengujian**")
        st.write(
            "Penerapan strategi *Curriculum Learning* meningkatkan capaian Accuracy, Precision, F1-Score, "
            "dan ROC-AUC dibandingkan pelatihan acak standar. Selain itu, jumlah kesalahan prediksi positif palsu "
            "(*False Positive*) berkurang dari 242 menjadi 212 pelanggan dengan nilai *Validation Loss* akhir yang lebih rendah."
        )

# ==========================================
# TAB 3: KONSEP & VISUALISASI CURRICULUM LEARNING
# ==========================================
with tab3:
    st.subheader("Mekanisme Curriculum Learning pada Arsitektur MLP")
    st.write(
        "Pada pelatihan jaringan saraf tiruan konvensional, seluruh data latih diacak sejak awal iterasi (*epoch*). "
        "Sampel dengan tingkat kesulitan tinggi atau pencilan (*outliers*) dapat memengaruhi pembaruan bobot gradien pada fase awal pelatihan."
    )
    st.markdown("""
Dalam penelitian ini, pendekatan *Curriculum Learning* (Bengio et al., 2009) diterapkan melalui dua komponen utama:
1. **Scoring Function:** Mengukur tingkat kesulitan tiap sampel latih menggunakan *Binary Cross-Entropy Loss* dari model referensi (*skor termudah = 0.0025*, *skor tersulit = 4.9284*).
2. **Linear Pacing Function:** Mengatur proporsi data latih secara bertahap dimulai dari **30% data termudah** pada *epoch* ke-1 hingga mencakup **100% data latih** pada *epoch* ke-35.
    """)

    st.divider()
    st.subheader("Visualisasi Proses Pelatihan dan Evaluasi")

    img_col1, img_col2 = st.columns(2, gap="large")
    with img_col1:
        if os.path.exists("pacing_function.png"):
            st.image("pacing_function.png", caption="Jadwal Penambahan Data Latih (Linear Pacing Function)", use_container_width=True)
        else:
            st.caption("Berkas `pacing_function.png` belum tersedia di direktori proyek.")

    with img_col2:
        if os.path.exists("kurva_loss.png"):
            st.image("kurva_loss.png", caption="Perbandingan Training & Validation Loss per Epoch", use_container_width=True)
        else:
            st.caption("Berkas `kurva_loss.png` belum tersedia di direktori proyek.")

    if os.path.exists("evaluasi_model.png"):
        st.image("evaluasi_model.png", caption="Confusion Matrix dan Kurva ROC-AUC Kedua Model", use_container_width=True)