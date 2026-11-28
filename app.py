import streamlit as st
import joblib
import pandas as pd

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
    st.caption("Experience ke hisaab se Salary ka poora analysis")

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
        st.info(f"Jitna zyada Experience, utni zyada Salary!\n\nSab se zyada salary {df['Salary'].max():,.0f} hai, {df.loc[df['Salary'].idxmax(), 'YearsExperience']} saal ke experience pe.")

# ---------- PREDICT PAGE ----------
elif menu == "🔮 Predict Salary":
    st.title("🔮 Salary Prediction")
    st.caption("Apni details bharein, model salary batayega")

    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Full Name", "Arshia")
        age = st.number_input("Age", 18, 65, 25)
        edu = st.selectbox("Education", ["Bachelor", "Master", "PhD", "Diploma"])
    with col2:
        job = st.selectbox("Job Title", ["Data Scientist", "Software Engineer", "Manager", "Analyst", "Designer", "HR"])
        dept = st.selectbox("Department", ["IT", "Finance", "HR", "Marketing"])
        exp = st.slider("Years of Experience", 0.0, 40.0, 2.0, 0.5)

    if st.button("Predict Salary ✨"):
        pred = model.predict([[exp]])[0]
        st.divider()
        st.success(f"Hello {name} 👋")
        st.markdown(f"### Predicted Salary: **Rs. {pred:,.0f}**")
        st.write(f"**Job:** {job} | **Department:** {dept} | **Education:** {edu} | **Age:** {age} | **Experience:** {exp} years")
        st.progress(min(int(exp*10), 100))

# ---------- DATA PAGE ----------
else:
    st.title("📋 Full Data")
    st.caption("Poora dataset neeche hai, search bhi kar sakti ho")
    search = st.text_input("Search Salary (e.g. 50000)", "")
    if search:
        df_show = df[df["Salary"].astype(str).str.contains(search)]
    else:
        df_show = df
    st.dataframe(df_show, use_container_width=True)
    st.download_button("⬇️ Download Data as CSV", df.to_csv(index=False), "salary_data.csv")
