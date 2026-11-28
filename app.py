import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Salary Dashboard")
st.title("Employee Salary Prediction")

try:
    model = joblib.load("linear_regression_model.joblib")
    columns = list(getattr(model, "feature_names_in_", ["YearsExperience", "Age"]))
    st.success("Model load ho gaya!")
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

st.write("Apni details bharein:")

exp = st.number_input("Years of Experience", 0.0, 40.0, 2.0)
age = st.number_input("Age", 18, 65, 25)

if st.button("Predict Salary"):
    data = {c: 0 for c in columns}
    if "YearsExperience" in data:
        data["YearsExperience"] = exp
    if "Age" in data:
        data["Age"] = age
    df = pd.DataFrame([data])
    pred = model.predict(df[columns])[0]
    st.success(f"Predicted Salary: {pred:,.0f}")
