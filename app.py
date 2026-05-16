from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Literal
import joblib
import numpy as np
import os

app = FastAPI(
    title="Manhole Gas ML Prediction API",
    description="Predict risk levels for manhole gas based on sensor readings",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model
model_path = os.getenv("MODEL_PATH", "risk_model.pkl")
try:
    risk_model = joblib.load(model_path)
except FileNotFoundError:
    raise RuntimeError(f"Model file not found at {model_path}")
except Exception as e:
    raise RuntimeError(f"Error loading model: {str(e)}")


# Request model
class PredictRequest(BaseModel):
    mq6: float
    mq7: float
    humidity: float
    temperature: float


# Response model
class PredictResponse(BaseModel):
    risk_score: float
    status: Literal["SAFE", "WARNING", "DANGER"]


def determine_status(risk_score: float) -> Literal["SAFE", "WARNING", "DANGER"]:
    """
    Determine status based on risk score.
    Customize thresholds based on your model's risk scale.
    """
    if risk_score < 0.33:
        return "SAFE"
    elif risk_score < 0.66:
        return "WARNING"
    else:
        return "DANGER"


@app.get("/healthz")
async def health_check():
    """
    Health check endpoint to verify API is running.
    """
    return {"status": "healthy", "message": "API is operational"}


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Predict risk level for manhole gas based on sensor readings.
    
    Args:
        request: PredictRequest with sensor data (mq6, mq7, humidity, temperature)
    
    Returns:
        PredictResponse with risk_score and status
    
    Raises:
        HTTPException: If prediction fails
    """
    try:
        # Prepare features in the correct order
        features = np.array([[request.mq6, request.mq7, request.humidity, request.temperature]])
        
        # Make prediction
        risk_score = risk_model.predict(features)[0]
        
        # Normalize risk_score to 0-1 range if needed
        # Adjust this based on your model's output scale
        if risk_score > 1.0:
            risk_score = min(risk_score / 100.0, 1.0)  # Normalize if score is 0-100
        elif risk_score < 0.0:
            risk_score = 0.0
        
        # Determine status
        status = determine_status(risk_score)
        
        return PredictResponse(risk_score=risk_score, status=status)
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
