import os
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "artifacts/model.pkl"
PREPROCESSOR_PATH = "artifacts/preprocessor.pkl"

_model = None
_preprocessor = None


def _load_artifacts():
    global _model, _preprocessor
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run training first: "
                "python -m src.pipeline.train_pipeline"
            )
        _model = joblib.load(MODEL_PATH)
    if _preprocessor is None:
        if not os.path.exists(PREPROCESSOR_PATH):
            raise FileNotFoundError(
                f"Preprocessor not found at {PREPROCESSOR_PATH}. Run training first: "
                "python -m src.pipeline.train_pipeline"
            )
        _preprocessor = joblib.load(PREPROCESSOR_PATH)


def predict(input_data: dict) -> int:
    """
    Accept a dict with original column names and return 1 (Churned) or 0 (Stayed).
    """
    _load_artifacts()
    df = pd.DataFrame([input_data])
    X = _preprocessor.transform(df)
    return int(_model.predict(X)[0])
