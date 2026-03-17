import os
import joblib
import pandas as pd
from src.components.data_ingestion import load_data
from src.components.data_transformation import transform_data
from src.components.model_trainer import train_model
from src.logger import logging


def run_training():
    logging.info("Starting training pipeline")

    data_path = "data/raw/telecom_customer_churn.csv"
    zip_path = "data/raw/telecom_zipcode_population.csv"

    df = load_data(data_path)
    logging.info(f"Loaded dataset: {df.shape}")

    # Merge zip population if available
    if os.path.exists(zip_path):
        zip_df = pd.read_csv(zip_path)[['Zip Code', 'Population']].rename(
            columns={'Population': 'zip_population'}
        )
        df = df.merge(zip_df, on='Zip Code', how='left')
        logging.info("Merged zip population data")

    X, y, preprocessor = transform_data(df)
    logging.info(f"Transformed data: {X.shape}")

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(preprocessor, "artifacts/preprocessor.pkl")
    logging.info("Preprocessor saved to artifacts/preprocessor.pkl")

    train_model(X, y)
    logging.info("Training complete. Model saved to artifacts/model.pkl")


if __name__ == "__main__":
    run_training()
