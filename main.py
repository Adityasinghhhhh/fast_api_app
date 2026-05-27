from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load trained model
model = joblib.load("model.pkl")

# Create FastAPI app
app = FastAPI()

# Input schema
class WeatherData(BaseModel):
    MinTemp: float
    MaxTemp: float
    Rainfall: float
    Evaporation: float
    Sunshine: float
    WindGustSpeed: float

# Home route
@app.get("/")
def home():
    return {"message": "Weather Prediction API Running"}

# Prediction route
@app.post("/predict")
def predict(data: WeatherData):

    input_data = np.array([[
        data.MinTemp,
        data.MaxTemp,
        data.Rainfall,
        data.Evaporation,
        data.Sunshine,
        data.WindGustSpeed
    ]])

    prediction = model.predict(input_data)[0]

    result = "Yes" if prediction == 1 else "No"

    return {
        "RainTomorrow Prediction": result
    }