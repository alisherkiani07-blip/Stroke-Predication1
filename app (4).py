import streamlit as st
import pandas as pd
import joblib

THRESHOLD = 0.5

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

st.title("Stroke Risk Prediction (KNN)")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 1, 100, 40)
    hypertension = st.selectbox("Hypertension", [0, 1])
    heart_disease = st.selectbox("Heart Disease", [0, 1])
    ever_married = st.selectbox("Ever Married", ["Yes", "No"])
with col2:
    work_type = st.selectbox("Work Type", ["Private", "Self-employed",
                             "Govt_job", "children", "Never_worked"])
    residence = st.selectbox("Residence Type", ["Urban", "Rural"])
    glucose = st.number_input("Avg Glucose Level", 50.0, 300.0, 100.0)
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    smoking = st.selectbox("Smoking Status", ["never smoked", "formerly smoked",
                           "smokes", "Unknown"])

if st.button("Predict"):
    row = pd.DataFrame([{
        "gender": gender, "age": age, "hypertension": hypertension,
        "heart_disease": heart_disease, "ever_married": ever_married,
        "work_type": work_type, "Residence_type": residence,
        "avg_glucose_level": glucose, "bmi": bmi, "smoking_status": smoking,
    }])
    p = model.predict_proba(row)[0][1]
    st.metric("Stroke risk score", f"{p*100:.1f}%")
    if p >= THRESHOLD:
        st.error("Risk zyada hai")
    else:
        st.success("Risk kam hai")
    st.caption("Ye sirf seekhne ka project hai, medical advice nahi.")
