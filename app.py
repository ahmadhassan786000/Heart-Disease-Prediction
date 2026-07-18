import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

from src.data_cleaning import load_and_clean_data

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")

MODEL_PATH = Path("models/heart_model.pkl")
DATASET_PATH = Path("datasets/2022/heart_2022_with_nans.csv")


def load_model_and_features():
    model = joblib.load(MODEL_PATH)
    cleaned_df = load_and_clean_data(DATASET_PATH)
    feature_columns = [col for col in cleaned_df.columns if col != "HadHeartAttack_Yes"]
    return model, cleaned_df, feature_columns


model, cleaned_df, feature_columns = load_model_and_features()


def build_input_dataframe(age_category, sex, general_health, physical_health_days,
                          mental_health_days, physical_activity, sleep_hours,
                          smoker_status, diabetes, bmi):
    feature_values = {col: 0 for col in feature_columns}

    numeric_features = {
        "PhysicalHealthDays": physical_health_days,
        "MentalHealthDays": mental_health_days,
        "SleepHours": sleep_hours,
        "BMI": bmi,
    }

    for column, value in numeric_features.items():
        if column in feature_columns:
            feature_values[column] = value

    categorical_mappings = {
        "Sex": [("Male", "Sex_Male")],
        "GeneralHealth": [("Fair", "GeneralHealth_Fair"), ("Good", "GeneralHealth_Good"), ("Poor", "GeneralHealth_Poor"), ("Very good", "GeneralHealth_Very good")],
        "PhysicalActivities": [("Yes", "PhysicalActivities_Yes")],
        "SmokerStatus": [("Current smoker - now smokes some days", "SmokerStatus_Current smoker - now smokes some days"), ("Former smoker", "SmokerStatus_Former smoker"), ("Never smoked", "SmokerStatus_Never smoked")],
        "HadDiabetes": [("No, pre-diabetes or borderline diabetes", "HadDiabetes_No, pre-diabetes or borderline diabetes"), ("Yes", "HadDiabetes_Yes")],
    }

    for raw_col, encoded_options in categorical_mappings.items():
        selected_value = None
        if raw_col == "Sex":
            selected_value = sex
        elif raw_col == "GeneralHealth":
            selected_value = general_health
        elif raw_col == "PhysicalActivities":
            selected_value = physical_activity
        elif raw_col == "SmokerStatus":
            selected_value = smoker_status
        elif raw_col == "HadDiabetes":
            selected_value = diabetes

        for option_value, encoded_col in encoded_options:
            if selected_value == option_value and encoded_col in feature_columns:
                feature_values[encoded_col] = 1

    if age_category and f"AgeCategory_{age_category}" in feature_columns:
        feature_values[f"AgeCategory_{age_category}"] = 1

    return pd.DataFrame([feature_values])[feature_columns]


st.title("❤️ Heart Disease Risk Predictor")
st.write("Enter 10 key health details to estimate the likelihood of heart disease.")

age_category = st.selectbox(
    "Age Category",
    [
        "Age 18 to 24",
        "Age 25 to 29",
        "Age 30 to 34",
        "Age 35 to 39",
        "Age 40 to 44",
        "Age 45 to 49",
        "Age 50 to 54",
        "Age 55 to 59",
        "Age 60 to 64",
        "Age 65 to 69",
        "Age 70 to 74",
        "Age 75 to 79",
        "Age 80 or older",
    ],
)

sex = st.selectbox("Sex", ["Female", "Male"])
general_health = st.selectbox("General Health", ["Excellent", "Fair", "Good", "Poor", "Very good"])
physical_health_days = st.number_input("Physical Health Days", min_value=0, max_value=30, value=2)
mental_health_days = st.number_input("Mental Health Days", min_value=0, max_value=30, value=3)
physical_activity = st.selectbox("Physical Activities", ["No", "Yes"])
sleep_hours = st.number_input("Sleep Hours", min_value=0, max_value=24, value=7)
smoker_status = st.selectbox(
    "Smoker Status",
    ["Never smoked", "Former smoker", "Current smoker - now smokes some days", "Current smoker - now smokes every day"],
)
diabetes = st.selectbox("Diabetes Status", ["No", "No, pre-diabetes or borderline diabetes", "Yes", "Yes, but only during pregnancy (female)"])
bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=25.0)

if st.button("Predict Risk"):
    input_df = build_input_dataframe(
        age_category=age_category,
        sex=sex,
        general_health=general_health,
        physical_health_days=physical_health_days,
        mental_health_days=mental_health_days,
        physical_activity=physical_activity,
        sleep_hours=sleep_hours,
        smoker_status=smoker_status,
        diabetes=diabetes,
        bmi=bmi,
    )

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    risk_score = probabilities[1] * 100

    if prediction == 1:
        st.error(f"High risk of heart disease ({risk_score:.1f}% probability)")
    else:
        st.success(f"Low risk of heart disease ({risk_score:.1f}% probability)")