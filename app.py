import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(page_title="ML Salary Dashboard", layout="wide")

# ---------- DESIGN ----------
st.markdown("""
<style>
.main { background-color: #F6F7FB; }
div[data-testid="metric-container"] { background: white; padding: 18px; border-radius: 16px; box-shadow: 0 4px 14px rgba(0,0,0,0.06); border: 1px solid #EEEEEE; }
.stButton>button { background: #6C5CE7; color: white; border-radius: 12px; border: none; padding: 10px; font-weight: 700; width: 100%; }
.stButton>button:hover { background: #5A4BD1; color: white; }
</style>
""", unsafe_allow_html=True)

# ---------- LOAD ----------
model = joblib.load("linear_regression_model.joblib")
try:
    df = pd.read_csv("Salary_Data.csv")
except:
    df = pd.DataFrame({
        "YearsExperience":[1.1,1.3,1.5,2.0,2.2,2.9,3.0,3.2,3.2,3.7,3.9,4.0,4.0,4.1,4.5,4.9,5.1,5.3,5.9,6.0,6.8,7.1,7.9,8.2,8.7,9.0,9.5,9.6,10.3,10.5],
        "Salary":[39343,46205,37731,43525,39891,56642,60150,54445,64445,57189,63218,55794,56957,57081,61111,67938,66029,83088,81363,93940,91738,98273,101302,113812,109431,105582,116969,112635,122391,121872]
    })

# ---------- SIDEBAR ----------
st.sidebar.title("💼 ML Salary Dashboard")
menu = st.sidebar.radio("Go to:", ["🏠 Dashboard", "🔮 Predict Salary", "📋 Data"])
st.sidebar.divider()
st.sidebar.write("**Model:** Linear Regression")
st.sidebar.write("**Dataset:** Salary Data")
st.sidebar.success("Model Loaded ✅")

# ---------- DASHBOARD PAGE ----------
if menu == "🏠 Dashboard":
    st.title("📊 Salary Dashboard")
    st.caption("According to experience the salary analysis")

    # 4 boxes
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("👥 Total Employees", len(df))
    c2.metric("💰 Avg Salary", f"{df['Salary'].mean():,.0f}")
    c3.metric("⬆️ Highest Salary", f"{df['Salary'].max():,.0f}")
    c4.metric("⭐ Avg Experience", f"{df['YearsExperience'].mean():.1f} Years")

    st.divider()

    left, right = st.columns([2,1])
    with left:
        st.subheader("📈 Experience vs Salary Trend")
        st.line_chart(df, x="YearsExperience", y="Salary")
        st.subheader("📊 Salary Distribution")
        st.bar_chart(df["Salary"])

    with right:
        st.subheader("🏆 Top 5 Highest Salary")
        st.dataframe(df.sort_values("Salary", ascending=False).head(5), use_container_width=True, hide_index=True)
        st.subheader("⚡ Quick Insight")
        st.info(f"Salary relies on experince!\n\nhighest salary {df['Salary'].max():,.0f} hai, {df.loc[df['Salary'].idxmax(), 'YearsExperience']} year of experience.")

# ---------- PREDICT PAGE ----------
elif menu == "🔮 Predict Salary":
    st.title("🔮 Salary Prediction")
    st.caption("Enter details matching your dataset to predict Base Salary")

    model = joblib.load("linear_regression_model.joblib")
    encoder = joblib.load("encoder.joblib")
    scaler = joblib.load("scaler.joblib")
    numeric_col = joblib.load("numeric_col.joblib")
    categorical_col = joblib.load("categorical_col.joblib")

    cat_options = {}
    for idx, col in enumerate(categorical_col):
        opts = list(encoder.categories_[idx])
        cat_options[col] = opts if len(opts) > 0 else ["Other"]

    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Employee Name (Optional)", "Arshia")
        overtime_pay = st.number_input("Overtime_Pay", min_value=0.0, value=0.0, step=100.0)
        longevity_pay = st.number_input("Longevity_Pay", min_value=0.0, value=0.0, step=100.0)
        gender = st.selectbox("Gender", cat_options.get("Gender", ["F", "M"]))

    with col2:
        dept = st.selectbox("Department", cat_options.get("Department", ["IT"]))
        dept_name = st.selectbox("Department_Name", cat_options.get("Department_Name", ["Information Technology"]))
        division = st.selectbox("Division", cat_options.get("Division", ["General"]))
        grade = st.selectbox("Grade", cat_options.get("Grade", ["G1"]))

    if st.button("Predict Salary ✨"):
        values_map = {
            "Overtime_Pay": overtime_pay,
            "Longevity_Pay": longevity_pay,
            "Department": dept,
            "Department_Name": dept_name,
            "Division": division,
            "Gender": gender,
            "Grade": grade,
        }

        row_dict = {
            col: values_map.get(col, 0.0 if col in numeric_col else "")
            for col in list(numeric_col) + list(categorical_col)
        }
        input_df = pd.DataFrame([row_dict])

        num_part = input_df[numeric_col].values
        cat_part = encoder.transform(input_df[categorical_col])

        X_input = np.concatenate([num_part, cat_part], axis=1)
        X_input_scaled = scaler.transform(X_input)
        pred = model.predict(X_input_scaled)[0]

        st.divider()
        st.success(f"Hello {name} 👋")
        st.markdown(f"### Predicted Base Salary: **${pred:,.2f}**")
# ---------- DATA PAGE ----------
else:
    st.title("📋 Full Data")
    st.caption(" dataset under, you can also search")
    search = st.text_input("Search Salary (e.g. 50000)", "")
    if search:
        df_show = df[df["Salary"].astype(str).str.contains(search)]
    else:
        df_show = df
    st.dataframe(df_show, use_container_width=True)
    st.download_button("⬇️ Download Data as CSV", df.to_csv(index=False), "salary_data.csv")
