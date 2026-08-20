import streamlit as st
import pandas as pd
import joblib


# Load trained model and feature columns
model = joblib.load("student_model.pkl")
model_columns = joblib.load("model_columns.pkl")


# Page title
st.title("🎓 Student Performance Predictor")

st.write(
    "Enter the student's information below to predict their average score."
)


# User inputs
gender = st.selectbox(
    "Gender",
    ["female", "male"]
)

race = st.selectbox(
    "Race/Ethnicity",
    ["group A", "group B", "group C", "group D", "group E"]
)

parental_education = st.selectbox(
    "Parental Level of Education",
    [
        "some college",
        "associate's degree",
        "high school",
        "some high school",
        "bachelor's degree",
        "master's degree"
    ]
)

lunch = st.selectbox(
    "Lunch",
    ["standard", "free/reduced"]
)

test_preparation = st.selectbox(
    "Test Preparation Course",
    ["none", "completed"]
)


# Prediction button
if st.button("Predict Average Score"):

    # Create dataframe from user input
    input_data = pd.DataFrame({
        "gender": [gender],
        "race/ethnicity": [race],
        "parental level of education": [parental_education],
        "lunch": [lunch],
        "test preparation course": [test_preparation]
    })

    # Apply the same one-hot encoding used during training
    input_encoded = pd.get_dummies(input_data)

    # Make sure input has exactly the same columns as training data
    input_encoded = input_encoded.reindex(
        columns=model_columns,
        fill_value=False
    )

    # Make prediction
    prediction = model.predict(input_encoded)[0]

    # Display result
    st.success(
        f"Predicted Average Score: {prediction:.2f}"
    )