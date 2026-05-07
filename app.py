import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

# -------------------------
# LOAD DATA (SAFE PATH)
# -------------------------
BASE_DIR = os.path.dirname(__file__)

results_xgb = pd.read_csv(os.path.join(BASE_DIR, "results_xgb.csv"))
results_arima = pd.read_csv(os.path.join(BASE_DIR, "results_arima.csv"))
results_prophet = pd.read_csv(os.path.join(BASE_DIR, "results_prophet.csv"))

xgb_model = joblib.load(os.path.join(BASE_DIR, "xgb_model.pkl"))

# -------------------------
# UI TITLE
# -------------------------
st.title("📊 Sales Forecasting Dashboard (Multi-State)")

# -------------------------
# STATE SELECTION
# -------------------------
state = st.selectbox("Select State", results_xgb["State"].unique())

xgb_state = results_xgb[results_xgb["State"] == state]

# -------------------------
# MODEL COMPARISON
# -------------------------
st.subheader("📈 Model Performance Comparison")

comparison_df = pd.DataFrame({
    "Model": ["ARIMA", "Prophet", "XGBoost"],
    "MAE": [11.6e6, 16.9e6, 29.5e6],
    "RMSE": [12.6e6, 19.5e6, 30.3e6]
})

st.dataframe(comparison_df)

best_model = comparison_df.sort_values("RMSE").iloc[0]["Model"]

st.success(f"🏆 Best Model: {best_model}")

# -------------------------
# ACTUAL VS PREDICTED
# -------------------------
st.subheader(f"📉 Actual vs Predicted (XGBoost) - {state}")

fig, ax = plt.subplots()

ax.plot(xgb_state["Actual"].values, label="Actual")
ax.plot(xgb_state["Predicted"].values, label="Predicted")

ax.set_title("XGBoost Forecast")
ax.legend()

st.pyplot(fig)

# -------------------------
# ARIMA VIEW (OPTIONAL)
# -------------------------
st.subheader("📊 ARIMA Forecast")

fig2, ax2 = plt.subplots()

ax2.plot(results_arima["Actual"], label="Actual")
ax2.plot(results_arima["Predicted"], label="ARIMA Prediction")

ax2.legend()

st.pyplot(fig2)

# -------------------------
# PROPHET VIEW (OPTIONAL)
# -------------------------
st.subheader("📊 Prophet Forecast")

fig3, ax3 = plt.subplots()

ax3.plot(results_prophet["Actual"], label="Actual")
ax3.plot(results_prophet["Predicted"], label="Prophet Prediction")

ax3.legend()

st.pyplot(fig3)

# -------------------------
# FUTURE PREDICTION TABLE
# -------------------------
st.subheader("🔮 Next 8 Weeks Forecast (XGBoost)")

st.dataframe(xgb_state[["Date", "Predicted"]].tail(8))

# -------------------------
# SIMPLE MODEL INFO
# -------------------------
st.info("Model is trained using lag features, rolling statistics, and time-based features.")