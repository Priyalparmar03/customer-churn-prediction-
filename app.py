import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------
# Load Saved Files
# -------------------------

model = joblib.load(
    "models/churn_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

encoders = joblib.load(
    "models/encoders.pkl"
)

target_encoder = joblib.load(
    "models/target_encoder.pkl"
)

# -------------------------
# Streamlit Page Config
# -------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title(
    "📊 Customer Churn Prediction"
)

st.write(
    "Predict whether customer will churn or stay."
)

st.divider()

# -------------------------
# User Inputs
# -------------------------

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

with col2:

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1000.0
    )

# -------------------------
# Prediction
# -------------------------

if st.button(
    "Predict Churn"
):

    input_data = {

        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "Contract": contract,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    input_df = pd.DataFrame(
        [input_data]
    )

    # Encode categorical columns

    for col in input_df.columns:

        if col in encoders:

            try:

                input_df[col] = encoders[col].transform(
                    input_df[col]
                )

            except:

                st.error(
                    f"Encoding issue in column {col}"
                )

                st.stop()

    # Scale features

    scaled = scaler.transform(
        input_df
    )

    prediction = model.predict(
        scaled
    )

    probability = model.predict_proba(
        scaled
    )[0]

    churn_prob = probability[1] * 100

    st.divider()

    if prediction[0] == 1:

        st.error(
            f"⚠️ Customer Likely To Churn ({churn_prob:.2f}%)"
        )

    else:

        st.success(
            f"✅ Customer Likely To Stay ({100-churn_prob:.2f}%)"
        )

    st.subheader(
        "Prediction Confidence"
    )

    st.progress(
        int(churn_prob)
    )

    st.write(
        "Churn Probability:",
        round(churn_prob, 2),
        "%"
    )
