import streamlit as st
import requests

st.title("💳 Customer Churn Prediction")

# Inputs
credit_score = st.number_input("Credit Score", 300, 900)
age = st.number_input("Age", 18, 100)
tenure = st.number_input("Tenure", 0, 10)
balance = st.number_input("Balance", 0.0)
num_products = st.number_input("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary", 0.0)

geography = st.selectbox("Geography", ["Germany", "Spain", "France"])
gender = st.selectbox("Gender", ["Male", "Female"])

if st.button("Predict"):

    url = "http://api:8000/predict"

    payload = {
        "credit_score": credit_score,
        "age": age,
        "tenure": tenure,
        "balance": balance,
        "num_products": num_products,
        "has_cr_card": has_cr_card,
        "is_active_member": is_active_member,
        "estimated_salary": estimated_salary,
        "geography": geography,
        "gender": gender
    }

    response = requests.post(url, json=payload)

    if response.status_code == 200:
        result = response.json()
        prob = result["churn_probability"]
        pred = result["prediction"]

        st.write(f"### 🔮 Probability: {prob:.2f}")

        if pred == 1:
            st.error("⚠️ Customer likely to churn")
        else:
            st.success("✅ Customer not likely to churn")