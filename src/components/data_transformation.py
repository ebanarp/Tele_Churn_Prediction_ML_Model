import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

BINARY_COLS = [
    'Married', 'Phone Service', 'Multiple Lines', 'Internet Service',
    'Online Security', 'Online Backup', 'Device Protection Plan',
    'Premium Tech Support', 'Streaming TV', 'Streaming Movies',
    'Streaming Music', 'Unlimited Data', 'Paperless Billing',
]

CATEGORICAL_COLS = ['Gender', 'Offer', 'Internet Type', 'Contract', 'Payment Method']

NUMERIC_COLS = [
    'Age', 'Number of Dependents', 'Number of Referrals', 'Tenure in Months',
    'Avg Monthly Long Distance Charges', 'Avg Monthly GB Download',
    'Monthly Charge', 'Total Charges', 'Total Refunds',
    'Total Extra Data Charges', 'Total Long Distance Charges', 'Total Revenue',
    'zip_population',
]

DROP_COLS = [
    'Customer ID', 'Churn Category', 'Churn Reason',
    'City', 'Latitude', 'Longitude', 'Zip Code', 'Customer Status',
]


def build_preprocessor():
    binary_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(categories=[['No', 'Yes']] * len(BINARY_COLS))),
    ])

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')),
    ])

    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, NUMERIC_COLS),
        ('bin', binary_transformer, BINARY_COLS),
        ('cat', categorical_transformer, CATEGORICAL_COLS),
    ], remainder='drop')

    return preprocessor


def transform_data(df: pd.DataFrame):
    """Preprocess raw telecom DataFrame. Returns (X_transformed, y, fitted_preprocessor)."""
    df = df.copy()

    # Fix negative charge values
    charge_cols = ['Monthly Charge', 'Total Charges', 'Avg Monthly Long Distance Charges']
    for col in charge_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: max(x, 0) if pd.notnull(x) else x)

    # Keep only churn-relevant rows and encode target
    df = df[df['Customer Status'].isin(['Churned', 'Stayed'])].copy()
    y = (df['Customer Status'] == 'Churned').astype(int).reset_index(drop=True)

    # Ensure zip_population column exists
    if 'zip_population' not in df.columns:
        df['zip_population'] = np.nan

    # Drop columns not used as features
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=cols_to_drop)

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)

    return X_transformed, y, preprocessor
