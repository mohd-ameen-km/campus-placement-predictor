import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -----------------------------
# Load trained model and preprocessing tools
# -----------------------------
model = joblib.load("models/placement_model_v2.pkl")
scaler = joblib.load("models/scaler_v2.pkl")
label_encoders = joblib.load("models/label_encoders_v2.pkl")

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Campus Placement Predictor", page_icon="🎓", layout="centered")

st.title("🎓 Campus Placement Prediction App")
st.markdown("#### Predict whether a student is likely to be placed based on their academic and skill profile.")

st.divider()

# -----------------------------
# Input fields
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, step=0.1)
    internships = st.number_input("Number of Internships", min_value=0, max_value=10, step=1)
    projects = st.number_input("Number of Projects", min_value=0, max_value=10, step=1)
    workshops = st.number_input("Workshops/Certifications Attended", min_value=0, max_value=10, step=1)
    aptitude = st.number_input("Aptitude Test Score (out of 100)", min_value=0, max_value=100, step=1)

with col2:
    soft_skills = st.slider("Soft Skills Rating (1-5)", 1.0, 5.0, 3.0, step=0.1)
    extracurricular = st.selectbox("Participated in Extracurricular Activities?", ["Yes", "No"])
    training = st.selectbox("Completed Placement Training?", ["Yes", "No"])
    ssc_marks = st.number_input("SSC Marks (%)", min_value=0, max_value=100, step=1)
    hsc_marks = st.number_input("HSC Marks (%)", min_value=0, max_value=100, step=1)

st.divider()

# -----------------------------
# Prediction button
# -----------------------------
if st.button("🔍 Predict Placement Status"):

    # Encode categorical features
    extracurricular_encoded = label_encoders["ExtracurricularActivities"].transform([extracurricular])[0]
    training_encoded = label_encoders["PlacementTraining"].transform([training])[0]

    # Prepare the feature vector
    input_data = pd.DataFrame(
        [[cgpa, internships, projects, workshops, aptitude, soft_skills, extracurricular_encoded, training_encoded, ssc_marks, hsc_marks]],
        columns=[
            "CGPA",
            "Internships",
            "Projects",
            "Workshops/Certifications",
            "AptitudeTestScore",
            "SoftSkillsRating",
            "ExtracurricularActivities",
            "PlacementTraining",
            "SSC_Marks",
            "HSC_Marks",
        ]
    )

    # Scale numeric features
    input_scaled = scaler.transform(input_data)

    # Make prediction
    pred = model.predict(input_scaled)[0]
    result = label_encoders["PlacementStatus"].inverse_transform([pred])[0]

    # Show result
    if result == "Placed":
        st.success("🎉 Prediction: The student is **LIKELY TO BE PLACED!**")
    else:
        st.error("😕 Prediction: The student is **NOT LIKELY TO BE PLACED.**")

    # Optional: Show model confidence if available
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_scaled)[0]
        st.progress(float(proba[pred]))
        st.write(f"**Confidence:** {proba[pred]*100:.2f}%")

