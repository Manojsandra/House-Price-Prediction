from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np 
import pandas as pd
app = FastAPI()

model = joblib.load("house_price_prediction.pkl")
encoder = joblib.load("encoder.pkl")

@app.get("/model")
def model_status():
    return {"message" : "model loaded successfully"}

class HouseData(BaseModel):
    area_type : str
    location: str
    total_sqft: float
    bath: float
    balcony: float
    bhk: float

@app.get("/")
def home():
    return {"message:": "house price predicction API"}

@app.post("/predict")
def predict(data: HouseData):
    categorical_data = pd.DataFrame(
        [[data.area_type, data.location]],
        columns=["area_type","location"]
    )
    encoded = encoder.transform(categorical_data)

    numerical_data = np.array([[
        data.total_sqft,
        data.bath,
        data.balcony,
        data.bhk
    ]])
    final_data = np.hstack([
        numerical_data,
        encoded
    ])
    prediction = model.predict(final_data)
    return{
        "predicted_price": float(prediction[0])
    }