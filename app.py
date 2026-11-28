import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Salary Dashboard")
st.title("Employee Salary Prediction")

try:
    model = joblib.load("linear_regression_model.joblib")
    columns = joblib.load("model_columns.joblib")
    st.success("Model load ho gaya!")
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

st.write("Apni details bharein:")

exp = st.number_input("Years of Experience", 0.0, 40.0, 2.0)
age = st.number_input("Age", 18, 65, 25)
job = st.selectbox("Job Title", ["Data Scientist", "Software Engineer", "Manager", "Analyst"])
edu = st.selectbox("Education", ["Bachelor", "Master", "PhD"])

if st.button("Predict Salary"):
    # simple input banate hain
    data = {c: 0 for c in columns}
    if "YearsExperience" in data:
        data["YearsExperience"] = exp
    if "Age" in data:
        data["Age"] = age
    # jo column match karega wo bhar jayega
    df = pd.DataFrame([data])
    # extra columns jo model ne nahi dekhe wo hata do
    try:
        pred = model.predict(df[columns])[0]
    except:
        pred = model.predict(df)[0]
    st.success(f"Predicted Salary: {pred:,.0f}")
