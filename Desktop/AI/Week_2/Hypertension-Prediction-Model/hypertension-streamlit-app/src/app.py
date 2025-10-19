import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
from src.preprocess import preprocess_input
from src.utils import load_data

# Load the trained model
model = joblib.load("src/model.pkl")

# Set up the Streamlit app
st.title("Hypertension Risk Prediction")
st.write("Enter the following details to predict the risk of hypertension:")

# User input fields
age = st.number_input("Age", min_value=0, max_value=120, value=30)
gender = st.selectbox("Gender", options=["Male", "Female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0)
blood_pressure = st.number_input("Blood Pressure", min_value=70, max_value=200, value=120)

# Prepare input data for prediction
input_data = pd.DataFrame({
    "Age": [age],
    "Gender": [1 if gender == "Male" else 0],  # Assuming binary encoding
    "BMI": [bmi],
    "Blood_Pressure": [blood_pressure]
})

# Preprocess the input data
input_data_scaled = preprocess_input(input_data)

# Make prediction
if st.button("Predict"):
    prediction = model.predict(input_data_scaled)
    probability = model.predict_proba(input_data_scaled)[:, 1]
    
    if prediction[0] == 1:
        st.success(f"Risk of Hypertension: Yes (Probability: {probability[0]:.2f})")
    else:
        st.success(f"Risk of Hypertension: No (Probability: {probability[0]:.2f})")