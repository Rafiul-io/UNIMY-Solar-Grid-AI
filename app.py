import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="UNIMY AI - Smart Grid Solar Classifier",
    page_icon="☀️",
    layout="wide",
)

# Header Banner
st.title("☀️ Smart Grid Solar Power Generation Classifier")
st.markdown(
    "**UNIMY — Artificial Intelligence (Group 5)** | **Lecturer:** Prof. Dr."
    " Habibollah Haron | **Group Leader:** Rafiul Mostofa (BDS25124559)"
)

if not os.path.exists("solar_rf_model.pkl"):
  st.error(
      "⚠️ Model artifact `solar_rf_model.pkl` not found! Please run `python"
      " generate_data.py` and `python train_pipeline.py` first."
  )
  st.stop()

artifact = joblib.load("solar_rf_model.pkl")
model = artifact["model"]
scaler = artifact["scaler"]
lower_lim, upper_lim = artifact["thresholds"]
feature_cols = artifact["feature_cols"]
metrics = artifact["metrics"]

st.success(
    f"✅ Serialized Artifact Loaded (`solar_rf_model.pkl`) | Random Forest (200"
    f" Trees) | Quantile Cutoffs: Low ≤ {lower_lim:.1f} kW, High >"
    f" {upper_lim:.1f} kW"
)

tab1, tab2, tab3 = st.tabs([
    "🎛️ Live Grid Operator Console",
    "📊 RF vs. SVM Benchmark & Importance",
    "👥 Group 5 Team & Architecture",
])

with tab1:
  col_in, col_out = st.columns([1.2, 1])

  with col_in:
    st.subheader("1. Real-Time Sensor & Temporal Inputs (15 Features)")
    c1, c2, c3 = st.columns(3)
    ghi = c1.slider("GHI (W/m²)", 10.0, 1050.0, 780.0)
    dni = c2.slider("DNI (W/m²)", 0.0, 950.0, 620.0)
    dhi = c3.slider("DHI (W/m²)", 0.0, 450.0, 160.0)

    c4, c5, c6 = st.columns(3)
    amb_temp = c4.slider("Ambient Temp (°C)", 15.0, 45.0, 31.0)
    mod_temp = c5.slider("Module Temp (°C)", 15.0, 68.0, 44.0)
    humidity = c6.slider("Humidity (%)", 20.0, 100.0, 58.0)

    c7, c8, c9 = st.columns(3)
    cloud = c7.slider("Cloud Cover (%)", 0.0, 100.0, 18.0)
    wind = c8.slider("Wind Speed (m/s)", 0.2, 15.0, 3.2)
    pressure = c9.slider("Pressure (hPa)", 995.0, 1030.0, 1012.0)

    st.markdown("---")
    t1, t2, t3, t4 = st.columns(4)
    hour = t1.slider("Hour of Day (0-23)", 6, 18, 12)
    month = t2.slider("Month (1-12)", 1, 12, 6)
    ghi_lag1 = t3.number_input("GHI_Lag_1 (Prev Hr)", 0.0, 1050.0, 730.0)
    power_lag1 = t4.number_input("Power_Lag_1 (Prev kW)", 0.0, 550.0, 340.0)

  # Compute Cyclical Time Features
  hour_sin = np.sin(2 * np.pi * hour / 24.0)
  hour_cos = np.cos(2 * np.pi * hour / 24.0)
  month_sin = np.sin(2 * np.pi * month / 12.0)
  month_cos = np.cos(2 * np.pi * month / 12.0)

  input_row = pd.DataFrame(
      [[
          ghi,
          dni,
          dhi,
          amb_temp,
          mod_temp,
          humidity,
          cloud,
          wind,
          pressure,
          hour_sin,
          hour_cos,
          month_sin,
          month_cos,
          ghi_lag1,
          power_lag1,
      ]],
      columns=feature_cols,
  )

  scaled_input = scaler.transform(input_row)
  pred_class = model.predict(scaled_input)[0]
  probs = dict(zip(model.classes_, model.predict_proba(scaled_input)[0]))

  with col_out:
    st.subheader("2. Grid Operator Decision Output")
    if pred_class == "High":
      st.success("### ⚡ EXPECTED SOLAR TIER: HIGH")
      st.info(
          "**Grid Dispatch Advice:** Solar generation is optimal. Keep"
          " fossil-fuel backup generators on standby/offline and route surplus"
          " clean energy to urban distribution."
      )
    elif pred_class == "Medium":
      st.warning("### ⛅ EXPECTED SOLAR TIER: MEDIUM")
      st.info(
          "**Grid Dispatch Advice:** Moderate solar yield expected. Maintain"
          " spinning reserve readiness to handle potential cloud transients."
      )
    else:
      st.error("### 🌧️ EXPECTED SOLAR TIER: LOW")
      st.info(
          "**Grid Dispatch Advice:** Low solar output detected. Dispatch"
          " backup generators immediately to prevent grid voltage drops or"
          " urban brownouts."
      )

    st.markdown("#### 200-Tree Ensemble Voting Confidence:")
    for cls in ["High", "Medium", "Low"]:
      p_val = probs.get(cls, 0.0)
      st.write(f"**{cls}:** {p_val*100:.1f}%")
      st.progress(float(p_val))

    st.caption(
        f"Cyclical Encodings -> Hour_Sin: {hour_sin:.3f}, Hour_Cos:"
        f" {hour_cos:.3f} | Month_Sin: {month_sin:.3f}, Month_Cos:"
        f" {month_cos:.3f}"
    )

with tab2:
  st.subheader("Model Benchmark: Random Forest vs. SVM (RBF Kernel)")
  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Random Forest Accuracy", f"{metrics['rf_acc']*100:.2f}%")
  m2.metric("RF Training Time", f"{metrics['rf_time']:.2f} s")
  m3.metric("SVM (RBF) Accuracy", f"{metrics['svm_acc']*100:.2f}%")
  m4.metric("SVM Training Time", f"{metrics['svm_time']:.2f} s")

  c_left, c_right = st.columns(2)
  with c_left:
    st.markdown("#### 3×3 Confusion Matrix (Test Split)")
    cm_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual Low", "Actual Medium", "Actual High"],
        columns=["Pred Low", "Pred Medium", "Pred High"],
    )
    st.dataframe(cm_df, use_container_width=True)

  with c_right:
    st.markdown("#### Feature Importance Ranking (15 Features)")
    imp_series = pd.Series(metrics["feature_importances"]).sort_values(
        ascending=True
    )
    st.bar_chart(imp_series)

with tab3:
  st.subheader("UNIMY Group 5 Members")
  team_df = pd.DataFrame([
      {
          "No": 1,
          "Name": "RAFIUL MOSTOFA",
          "Student ID": "BDS 25124559",
          "Role": "Group Leader",
      },
      {
          "No": 2,
          "Name": "MD MUBTASIM FUAD MUNNA",
          "Student ID": "BDS 25124613",
          "Role": "Member",
      },
      {
          "No": 3,
          "Name": "ABDIRAHMAN MOHAMED HASAN",
          "Student ID": "BCS 25020042",
          "Role": "Member",
      },
      {
          "No": 4,
          "Name": "ABDULLAHI NUR ADAM",
          "Student ID": "B25090988",
          "Role": "Member",
      },
      {
          "No": 5,
          "Name": "ISLAM TAHMINA",
          "Student ID": "25020287",
          "Role": "Member",
      },
  ])
  st.table(team_df)
