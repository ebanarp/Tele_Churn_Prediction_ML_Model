from fastapi import FastAPI, HTTPException
from app.schema import ChurnRequest
from src.pipeline.predict_pipeline import predict

app = FastAPI(
    title="Telecom Churn Prediction API",
    description="Predict whether a telecom customer will churn based on their profile and usage.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return {"message": "Telecom Churn Prediction API Running"}


@app.post("/predict")
def prediction(request: ChurnRequest):
    try:
        result = predict(request.to_model_input())
        return {
            "churn_prediction": result,
            "churn_label": "Churned" if result == 1 else "Stayed",
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
