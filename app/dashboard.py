import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px

model = joblib.load("models/flood_model.pkl")

st.set_page_config(
    page_title="Jakarta Flood Warning",
    page_icon="🌊",
    layout="wide"
)

st.markdown("""
<style>
.big-title {
    font-size: 42px;
    font-weight: 800;
}
.subtitle {
    color: #9ca3af;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="big-title">🌊 Jakarta Flood Early Warning System</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Prediksi potensi banjir H+1 berdasarkan pola tinggi muka air historis.</div>',
    unsafe_allow_html=True
)

df = pd.read_csv("data/flood_ml_dataset.csv")
df["tanggal"] = pd.to_datetime(df["tanggal"])

# =========================
# SIDEBAR FILTER & INPUT
# =========================
st.sidebar.header("⚙️ Input Prediksi")

pintu_air_list = sorted(df["nama_pintu_air"].unique())

selected_gate = st.sidebar.selectbox(
    "Pilih Pintu Air",
    pintu_air_list
)

gate_code_map = {gate: code for code, gate in enumerate(pintu_air_list)}
pintu_air_code = gate_code_map[selected_gate]

filtered = df[df["nama_pintu_air"] == selected_gate].sort_values("tanggal")

latest_rows = filtered.tail(3)

default_lag1 = int(latest_rows["tinggi_air"].iloc[-1]) if len(latest_rows) >= 1 else 500
default_lag2 = int(latest_rows["tinggi_air"].iloc[-2]) if len(latest_rows) >= 2 else 450
default_lag3 = int(latest_rows["tinggi_air"].iloc[-3]) if len(latest_rows) >= 3 else 400
default_mean_3 = int(np.mean([default_lag1, default_lag2, default_lag3]))

lag1 = st.sidebar.number_input("Tinggi Air H-1", value=default_lag1)
lag2 = st.sidebar.number_input("Tinggi Air H-2", value=default_lag2)
lag3 = st.sidebar.number_input("Tinggi Air H-3", value=default_lag3)
mean_3 = st.sidebar.number_input("Rata-rata 3 Hari", value=default_mean_3)

day = st.sidebar.slider("Hari", 1, 31, 15)
month = st.sidebar.slider("Bulan", 1, 12, 1)
dayofweek = st.sidebar.slider("Hari ke-", 0, 6, 2)

# =========================
# PREDICTION
# =========================
X = np.array([[lag1, lag2, lag3, mean_3, day, month, dayofweek, pintu_air_code]])

proba = model.predict_proba(X)[0][1]
pred = model.predict(X)[0]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Flood Risk Probability", f"{proba * 100:.1f}%")

with col2:
    st.metric("Selected Gate", selected_gate)

with col3:
    status_text = "High Risk" if pred == 1 else "Safe"
    st.metric("Prediction Status", status_text)

if pred == 1:
    st.error("⚠️ POTENSI BANJIR TINGGI — sistem menyarankan monitoring intensif.")
else:
    st.success("✅ AMAN — risiko banjir relatif rendah.")

st.divider()

# =========================
# INPUT SIMULATION
# =========================
st.subheader("📊 Input Water Level Simulation")

input_df = pd.DataFrame({
    "Period": ["H-3", "H-2", "H-1", "3-Day Average"],
    "Water Level": [lag3, lag2, lag1, mean_3]
})

fig_input = px.bar(
    input_df,
    x="Period",
    y="Water Level",
    text="Water Level",
    title="Input Water Level Pattern"
)

fig_input.update_traces(
    texttemplate="%{text:.0f}",
    textposition="outside"
)

fig_input.update_layout(height=420)

st.plotly_chart(fig_input, use_container_width=True)

# =========================
# HISTORICAL TREND
# =========================
st.subheader("📈 Historical Water Level Trend")

daily = filtered.groupby("tanggal", as_index=False)["tinggi_air"].mean()

fig_trend = px.line(
    daily,
    x="tanggal",
    y="tinggi_air",
    title=f"Trend Tinggi Air - {selected_gate}",
    labels={
        "tanggal": "Tanggal",
        "tinggi_air": "Tinggi Air"
    }
)

fig_trend.add_hline(
    y=800,
    line_dash="dash",
    annotation_text="Risk Threshold",
    annotation_position="top left"
)

fig_trend.update_layout(height=480)

st.plotly_chart(fig_trend, use_container_width=True)

# =========================
# LABEL DISTRIBUTION
# =========================
st.subheader("🚨 Flood Risk Distribution")

label_counts = filtered["banjir_hplus1"].value_counts().reset_index()
label_counts.columns = ["label", "count"]

label_counts["label"] = label_counts["label"].map({
    0: "Safe",
    1: "Flood Risk"
})

fig_label = px.pie(
    label_counts,
    names="label",
    values="count",
    title=f"Distribusi Risiko Banjir - {selected_gate}",
    hole=0.45
)

st.plotly_chart(fig_label, use_container_width=True)

# =========================
# FEATURE IMPORTANCE
# =========================
st.subheader("🧠 Feature Importance")

fi = pd.read_csv("reports/feature_importance.csv")

fig_fi = px.bar(
    fi.sort_values("importance"),
    x="importance",
    y="feature",
    orientation="h",
    title="Most Important Features for Flood Prediction"
)

fig_fi.update_layout(height=420)

st.plotly_chart(fig_fi, use_container_width=True)

# =========================
# NOTES
# =========================
st.subheader("📌 Model Notes")

st.info("""
Model menggunakan time-based split untuk menghindari data leakage.
Target prediksi adalah potensi banjir H+1, sehingga sistem lebih realistis untuk early warning.
Feature Importance bersifat global, jadi tidak berubah saat memilih pintu air.
""")