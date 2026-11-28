import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.express as px

st.set_page_config(page_title="Employee Salary Prediction & ML Insights", layout="wide")

st.title("💼 Employee Salary Prediction & ML Insights Dashboard")
st.markdown("Predict employee salaries using your trained Linear Regression model or upload any custom model bundle.")

# --- Sidebar: File Uploader + Default Fallback ---
st.sidebar.header("📂 Model & Data Files")
st.sidebar.caption("Leave empty to use default local files, or upload your own model bundle.")

uploaded_model = st.sidebar.file_uploader("1. Trained Model (.joblib / .pkl)", type=["joblib", "pkl"])
uploaded_scaler = st.sidebar.file_uploader("2. Scaler (Optional, .joblib / .pkl)", type=["joblib", "pkl"])
uploaded_cols = st.sidebar.file_uploader("3. Model Columns (.joblib / .pkl)", type=["joblib", "pkl"])
uploaded_weights = st.sidebar.file_uploader("4. Model Weights (.json)", type=["json"])
uploaded_csv = st.sidebar.file_uploader("5. Dataset CSV (Optional, .csv)", type=["csv"])

DEFAULT_MODEL = "linear_regression assignment.joblib"
DEFAULT_SCALER = "scaler.joblib"
DEFAULT_COLS = "model_columns.joblib"
DEFAULT_WEIGHTS = "model_weights.json"
DEFAULT_CSV = "Salary_Data.csv"

def load_bundle():
    custom_mode = any([uploaded_model, uploaded_scaler, uploaded_cols, uploaded_weights])

    if uploaded_model is not None:
        model = joblib.load(uploaded_model)
    elif os.path.exists(DEFAULT_MODEL):
        model = joblib.load(DEFAULT_MODEL)
    else:
        return None, None, None, None, None, custom_mode

    scaler = None
    if uploaded_scaler is not None:
        scaler = joblib.load(uploaded_scaler)
    elif not uploaded_model and os.path.exists(DEFAULT_SCALER):
        scaler = joblib.load(DEFAULT_SCALER)

    weights = None
    if uploaded_weights is not None:
        weights = json.load(uploaded_weights)
    elif not uploaded_model and os.path.exists(DEFAULT_WEIGHTS):
        with open(DEFAULT_WEIGHTS, "r") as f:
            weights = json.load(f)

    # Prioritize exact fitted feature names from scaler or model first
    model_cols = None
    if scaler is not None and hasattr(scaler, "feature_names_in_"):
        model_cols = list(scaler.feature_names_in_)
    elif hasattr(model, "feature_names_in_"):
        model_cols = list(model.feature_names_in_)
    elif uploaded_cols is not None:
        model_cols = list(joblib.load(uploaded_cols))
    elif not uploaded_model and os.path.exists(DEFAULT_COLS):
        model_cols = list(joblib.load(DEFAULT_COLS))
    elif weights and "features" in weights:
        model_cols = list(weights["features"])

    df = None
    if uploaded_csv is not None:
        df = pd.read_csv(uploaded_csv)
    elif os.path.exists(DEFAULT_CSV):
        df = pd.read_csv(DEFAULT_CSV)

    return model, scaler, model_cols, weights, df, custom_mode

try:
    model, scaler, model_cols, weights, df, custom_mode = load_bundle()
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

if model is None or model_cols is None:
    st.warning("⚠️ Model ya feature columns file nahi mili. Default files folder mein rakhein ya sidebar se upload karein.")
    st.stop()

if custom_mode:
    st.sidebar.success("✅ Active: Custom Uploaded Model")
else:
    st.sidebar.info("ℹ️ Active: Default Local Model")

# --- Main Tabs ---
tab1, tab2, tab3 = st.tabs([
    "🎯 Salary Predictor & Feature Impact",
    "📊 Model Weights & Insights",
    "🗂️ Dataset Explorer"
])

# ==================== TAB 1: PREDICTOR ====================
with tab1:
    col_left, col_right = st.columns([1, 1.3], gap="large")

    with col_left:
        st.subheader("Employee Details")

        cat_groups = {}
        numeric_cols = []
        for col in model_cols:
            if "_" in col:
                prefix, category = col.split("_", 1)
                cat_groups.setdefault(prefix, []).append(category)
            else:
                numeric_cols.append(col)

        raw_inputs = {}
        for col in numeric_cols:
            col_lower = col.lower()
            if col_lower == "age":
                raw_inputs[col] = st.slider("Age", min_value=18, max_value=70, value=30)
            elif "experience" in col_lower:
                raw_inputs[col] = st.number_input("Years of Experience", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
            else:
                raw_inputs[col] = st.number_input(col, value=0.0)

        cat_inputs = {}
        for prefix, cats in cat_groups.items():
            options = list(cats)
            if prefix.lower() == "gender" and "Female" not in options:
                options = ["Female"] + options
            elif "education" in prefix.lower() and "Bachelor's" not in options:
                options = ["Bachelor's"] + options
            else:
                options = ["Baseline / Other"] + options
            cat_inputs[prefix] = st.selectbox(prefix, options)

        predict_clicked = st.button("🚀 Predict Salary", type="primary", use_container_width=True)

    with col_right:
        st.subheader("Prediction & Feature Impact")
        if predict_clicked:
            try:
                row_data = dict(raw_inputs)
                for prefix, selected_val in cat_inputs.items():
                    encoded_col = f"{prefix}_{selected_val}"
                    if encoded_col in model_cols:
                        row_data[encoded_col] = 1

                input_df = pd.DataFrame([row_data]).reindex(columns=model_cols, fill_value=0)

                if scaler is not None:
                    X_input = scaler.transform(input_df)
                else:
                    X_input = input_df.values

                pred_salary = float(np.array(model.predict(X_input)).flatten()[0])
                st.metric(label="Estimated Annual Salary", value=f"${pred_salary:,.2f}")

                if hasattr(model, "coef_"):
                    coefs = np.array(model.coef_).flatten()
                    n = min(len(model_cols), len(coefs))
                    impacts = X_input.flatten()[:n] * coefs[:n]
                    impact_df = pd.DataFrame({
                        "Feature": model_cols[:n],
                        "Impact ($)": impacts
                    }).sort_values(by="Impact ($)", ascending=True)

                    fig = px.bar(
                        impact_df,
                        x="Impact ($)",
                        y="Feature",
                        orientation="h",
                        color="Impact ($)",
                        color_continuous_scale=["#ef4444", "#94a3b8", "#10b981"],
                        title="Feature Contribution to Predicted Salary (vs. Base Intercept)"
                    )
                    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Prediction error: {e}")
        else:
            st.info("Left side par employee details select karke **Predict Salary** par click karein.")

# ==================== TAB 2: MODEL WEIGHTS ====================
with tab2:
    st.subheader("Trained Model Weights & Feature Importance")

    model_coefs = np.array(model.coef_).flatten().tolist() if hasattr(model, "coef_") else []
    model_intercept = float(np.array(model.intercept_).flatten()[0]) if hasattr(model, "intercept_") else 0.0

    feats = list(model_cols)
    coefs = model_coefs if len(model_coefs) == len(feats) else (
        np.array(weights.get("coefficients", [])).flatten().tolist() if weights else model_coefs
    )
    intercept = float(np.array(weights.get("intercept", model_intercept)).flatten()[0]) if weights else model_intercept

    min_len = min(len(feats), len(coefs))
    if min_len > 0:
        w_df = pd.DataFrame({
            "Feature": feats[:min_len],
            "Coefficient": coefs[:min_len]
        }).sort_values(by="Coefficient", ascending=True)

        top_pos = w_df.iloc[-1]
        top_neg = w_df.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Base Intercept", f"${intercept:,.2f}")
        k2.metric("Total Features", min_len)
        k3.metric("Strongest Positive Driver", str(top_pos["Feature"]), f"+{top_pos['Coefficient']:,.2f}")
        k4.metric("Lowest / Negative Driver", str(top_neg["Feature"]), f"{top_neg['Coefficient']:,.2f}")

        fig_w = px.bar(
            w_df,
            x="Coefficient",
            y="Feature",
            orientation="h",
            color="Coefficient",
            color_continuous_scale="Viridis",
            title="Model Coefficients (Feature Weights)"
        )
        st.plotly_chart(fig_w, use_container_width=True)

        if weights:
            with st.expander("View Raw `model_weights.json`"):
                st.json(weights)
    else:
        st.warning("Model weights available nahi hain.")

# ==================== TAB 3: DATASET EXPLORER ====================
with tab3:
    st.subheader("Dataset Explorer")
    if df is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", f"{df.shape[0]:,}")
        c2.metric("Total Columns", df.shape[1])
        c3.metric("Missing Values", int(df.isnull().sum().sum()))

        st.dataframe(df.head(20), use_container_width=True)

        col_a, col_b = st.columns(2)
        if "Salary" in df.columns:
            with col_a:
                st.plotly_chart(px.histogram(df, x="Salary", nbins=30, title="Salary Distribution"), use_container_width=True)

        if "Years of Experience" in df.columns and "Salary" in df.columns:
            with col_b:
                st.plotly_chart(
                    px.scatter(
                        df.dropna(subset=["Years of Experience", "Salary"]),
                        x="Years of Experience",
                        y="Salary",
                        color="Education Level" if "Education Level" in df.columns else None,
                        title="Experience vs. Salary"
                    ),
                    use_container_width=True
                )
    else:
        st.info("Dataset charts dekhne ke liye sidebar se `Salary_Data.csv` upload karein ya project folder mein rakhein.")
