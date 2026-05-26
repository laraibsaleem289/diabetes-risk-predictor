import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import urllib.request
import os

# ── Train model on startup ──────────────────────────────────────
@st.cache_resource  # trains once, stays in memory
def train_model():
    # Download dataset if not present
    os.makedirs("data", exist_ok=True)
    if not os.path.exists("data/diabetes.csv"):
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
            "data/diabetes.csv"
        )

    columns = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
               'Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']

    df = pd.read_csv("data/diabetes.csv", names=columns)

    if df['Pregnancies'].iloc[0] == 'Pregnancies':
        df = df.iloc[1:].reset_index(drop=True)
    df = df.astype(float)

    # Clean zero values
    for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
        df[col] = df[col].replace(0, np.nan)
    df.fillna(df.median(), inplace=True)

    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)

    return model, scaler

# ── Page setup ──────────────────────────────────────────────────
st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="centered")
st.title("🩺 Diabetes Risk Predictor")
st.markdown("Enter the patient's medical details below to assess diabetes risk.")
st.divider()

model, scaler = train_model()

# ── Input form ──────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    pregnancies      = st.number_input("Pregnancies",              min_value=0,   max_value=20,  value=1)
    glucose          = st.number_input("Glucose Level",            min_value=0,   max_value=300, value=110)
    blood_pressure   = st.number_input("Blood Pressure",           min_value=0,   max_value=200, value=70)
    skin_thickness   = st.number_input("Skin Thickness",           min_value=0,   max_value=100, value=20)

with col2:
    insulin          = st.number_input("Insulin Level",            min_value=0,   max_value=900, value=80)
    bmi              = st.number_input("BMI",                      min_value=0.0, max_value=70.0,value=25.0, step=0.1)
    diabetes_pedigree= st.number_input("Diabetes Pedigree Function",min_value=0.0,max_value=3.0, value=0.3,  step=0.01)
    age              = st.number_input("Age",                      min_value=1,   max_value=120, value=30)

st.divider()

# ── Predict ─────────────────────────────────────────────────────
if st.button("Predict Diabetes Risk", use_container_width=True, type="primary"):

    input_data   = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                               insulin, bmi, diabetes_pedigree, age]])
    input_scaled = scaler.transform(input_data)
    probability  = model.predict_proba(input_scaled)[0][1] * 100

    st.subheader("Result")
    st.metric(label="Diabetes Risk Score", value=f"{probability:.1f}%")
    st.progress(int(probability))

    if probability < 30:
        st.success("✅ LOW RISK — Patient is unlikely to have diabetes.")
    elif probability < 60:
        st.warning("⚠️ MODERATE RISK — Patient should consult a doctor.")
    else:
        st.error("🚨 HIGH RISK — Patient is likely diabetic. Immediate consultation advised.")

    with st.expander("See input summary"):
        st.write({
            "Pregnancies": pregnancies, "Glucose": glucose,
            "Blood Pressure": blood_pressure, "Skin Thickness": skin_thickness,
            "Insulin": insulin, "BMI": bmi,
            "Diabetes Pedigree": diabetes_pedigree, "Age": age
        })

st.divider()
st.caption("Built with scikit-learn & Streamlit — No saved model files needed")