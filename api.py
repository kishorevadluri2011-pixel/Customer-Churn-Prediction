from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# Load model & scaler
model = load_model("model/churn_model.h5")

with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

app = FastAPI(title="Churn Prediction API")

# Input schema
class CustomerData(BaseModel):
    credit_score: float
    age: float
    tenure: float
    balance: float
    num_products: float
    has_cr_card: int
    is_active_member: int
    estimated_salary: float
    geography: str
    gender: str

@app.get("/")
def home():
    return {"message": "Churn Prediction API is running 🚀"}

@app.post("/predict")
def predict(data: CustomerData):
    
    # Encoding
    geo_germany = 1 if data.geography == "Germany" else 0
    geo_spain = 1 if data.geography == "Spain" else 0
    gender_male = 1 if data.gender == "Male" else 0

    # Feature array
    input_data = np.array([[
        data.credit_score,
        data.age,
        data.tenure,
        data.balance,
        data.num_products,
        data.has_cr_card,
        data.is_active_member,
        data.estimated_salary,
        geo_germany,
        geo_spain,
        gender_male
    ]])

    # Scale
    input_scaled = scaler.transform(input_data)

    # Predict
    prob = model.predict(input_scaled)[0][0]
    prediction = int(prob > 0.5)

    return {
        "churn_probability": float(prob),
        "prediction": prediction
    }