import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load models
kmeans = joblib.load("models/kmeans_model.pkl")
churn_model = joblib.load("models/churn_model.pkl")

st.set_page_config(page_title="Customer Analytics", layout="wide")

st.title("Customer Segmentation & Retention Analysis")

menu = st.sidebar.selectbox(
    "Select Module",
    ["Customer Segmentation", "Churn Prediction"]
)

# CUSTOMER SEGMENTATION
if menu == "Customer Segmentation":
    st.header("Customer Segmentation")

    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly Charges", 10.0, 200.0, 70.0)
    total = st.number_input("Total Charges", 10.0, 10000.0, 2000.0)

    if st.button("Predict Segment"):
        data = np.array([[tenure, monthly, total]])
        segment = kmeans.predict(data)[0]

        st.success(f"Customer belongs to Segment {segment}")

        st.info("""
        Segment Meaning:
        - Segment 0 → Low Value Customers
        - Segment 1 → High Value Customers
        - Segment 2 → Medium Value Customers
        """)

# CHURN PREDICTION
if menu == "Churn Prediction":
    st.header("Churn Prediction")

    st.warning("Enter values similar to dataset encoding")

    features = [
        st.number_input("Gender (0=Female, 1=Male)", 0, 1),
        st.number_input("SeniorCitizen (0/1)", 0, 1),
        st.number_input("Partner (0/1)", 0, 1),
        st.number_input("Dependents (0/1)", 0, 1),
        st.slider("Tenure", 0, 72),
        st.number_input("Monthly Charges", 10.0, 200.0),
        st.number_input("Total Charges", 10.0, 10000.0)
    ]

    if st.button("Predict Churn"):
        data = np.array([features])
        result = churn_model.predict(data)[0]

        if result == 1:
            st.error("Customer is likely to CHURN")
        else:
            st.success("Customer is likely to STAY")
