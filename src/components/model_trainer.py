import os
import joblib
from xgboost import XGBClassifier


def train_model(X, y):
    """Train tuned XGBoost model (best params from notebook: recall=0.76) and save to artifacts/."""
    os.makedirs("artifacts", exist_ok=True)

    model = XGBClassifier(
        random_state=1,
        eval_metric="logloss",
        n_estimators=50,
        learning_rate=0.1,
        gamma=1,
        scale_pos_weight=2,
        subsample=0.9,
    )
    model.fit(X, y)
    joblib.dump(model, "artifacts/model.pkl")
    return model
