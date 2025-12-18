from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn

app = FastAPI()

# Load the trained model
model = joblib.load("best_model.pkl")

# Define the input data format
class InputData(BaseModel):
    age: int
    education: int
    gender: int
    workclass: int
    hours_per_week: int

@app.get("/")
def home():
    return {"message": "Income Prediction API is running"}

@app.post("/predict")
def predict(data: InputData):
    # Convert input to dataframe
    df = pd.DataFrame([data.dict()])
    
    # Make prediction
    prediction = model.predict(df)
    prob = model.predict_proba(df).max()
    
    result = ">50K" if prediction[0] == 1 else "<=50K"
    return {"prediction": result, "confidence": float(prob)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)