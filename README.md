# Telecom Customer Churn Prediction

A production-ready machine learning system that predicts whether a telecom customer will churn, built with XGBoost and served via a FastAPI REST API.

---

## Project Structure

```
Tele_Churn_Prediction_ML_Model/
│
├── app/                        # FastAPI application
│   ├── main.py                 # API routes: GET /, GET /health, POST /predict
│   └── schema.py               # Pydantic request model (ChurnRequest) with 31 input fields
│
├── src/                        # Core ML source code
│   ├── components/
│   │   ├── data_ingestion.py   # Loads raw CSV into a DataFrame
│   │   ├── data_transformation.py  # sklearn ColumnTransformer pipeline (imputation, encoding)
│   │   └── model_trainer.py    # Trains tuned XGBoost model and saves to artifacts/
│   │
│   ├── pipeline/
│   │   ├── train_pipeline.py   # Orchestrates: load → transform → train → save artifacts
│   │   └── predict_pipeline.py # Loads artifacts lazily and serves predictions
│   │
│   └── utils/
│       └── helper.py           # Shared utility functions
│
├── notebooks/
│   └── notebook_churn_prediction.ipynb  # EDA, model comparison, hyperparameter tuning
│
├── tests/
│   └── test_prediction.py      # API and schema tests (pytest)
│
├── data/
│   └── raw/                    # Place your source CSVs here (not committed)
│       ├── telecom_customer_churn.csv
│       └── telecom_zipcode_population.csv  (optional)
│
├── artifacts/                  # Saved model and preprocessor (generated after training)
│   ├── model.pkl
│   └── preprocessor.pkl
│
├── Dockerfile                  # Production Docker image (python:3.10-slim, non-root user)
├── .dockerignore
├── requirements.txt            # Pinned dependencies
└── setup.py
```

---

## Flow Diagrams

### Training Flow

```mermaid
flowchart TD
    A([Start Training]) --> B[data/raw/telecom_customer_churn.csv]
    B --> C{telecom_zipcode_population.csv\nexists?}
    C -- Yes --> D[Merge zip_population on Zip Code]
    C -- No --> E[zip_population = NaN]
    D --> F[data_ingestion.py\nLoad DataFrame]
    E --> F
    F --> G[data_transformation.py]

    subG[ColumnTransformer Pipeline]
    G --> subG
    subG --> G1[Numeric cols\nMedian Imputer]
    subG --> G2[Binary cols Yes/No\nImputer → OrdinalEncoder]
    subG --> G3[Categorical cols\nImputer → OneHotEncoder]

    G1 & G2 & G3 --> H[Fitted Preprocessor]
    H --> I[Transform X → X_transformed]
    I --> J[model_trainer.py\nXGBoost fit on X_transformed, y]
    H --> K[(artifacts/preprocessor.pkl)]
    J --> L[(artifacts/model.pkl)]
    L --> M([Training Complete])
    K --> M
```

---

### Prediction Flow

```mermaid
flowchart TD
    A([Client]) -->|POST /predict\nJSON body| B[FastAPI app/main.py]
    B --> C[Pydantic ChurnRequest\nValidate & parse input]
    C -->|422 Unprocessable| ERR1([Validation Error])
    C --> D[to_model_input\nMap snake_case → original column names]
    D --> E[predict_pipeline.py]

    E --> F{Artifacts\nloaded?}
    F -- No --> G[Load artifacts/preprocessor.pkl\nLoad artifacts/model.pkl]
    G -->|File not found| ERR2([503 Service Unavailable\nRun training first])
    G --> H[Cache in memory]
    F -- Yes --> H

    H --> I[preprocessor.transform\nImpute + Encode input]
    I --> J[model.predict\nXGBoost inference]
    J --> K{Result}
    K -- 1 --> L([Churned])
    K -- 0 --> M([Stayed])
    L & M -->|JSON response| A
```

---

## How It Works

### 1. Data & Features

The model is trained on the [Telecom Customer Churn](https://www.kaggle.com/) dataset (~7,000 customers, 38 columns). After preprocessing, 31 features are used:

| Type | Features |
|------|----------|
| Numeric | Age, Tenure in Months, Monthly Charge, Total Charges, Total Revenue, Avg Monthly GB Download, and more |
| Binary (Yes/No) | Married, Phone Service, Internet Service, Online Security, Streaming TV/Movies/Music, and more |
| Categorical | Gender, Offer, Internet Type, Contract, Payment Method |
| Optional | `zip_population` (merged from a secondary CSV; imputed with median if missing) |

**Target:** `Customer Status` → `Churned` (1) or `Stayed` (0)

### 2. Preprocessing Pipeline

Implemented in [data_transformation.py](src/components/data_transformation.py) using a sklearn `ColumnTransformer`:

- **Numeric columns** — median imputation for missing values
- **Binary columns** — most-frequent imputation → `OrdinalEncoder` maps `No→0`, `Yes→1`
- **Categorical columns** — most-frequent imputation → `OneHotEncoder` (drop first to avoid multicollinearity)

The fitted preprocessor is saved to `artifacts/preprocessor.pkl` so predictions use identical transformations as training.

### 3. Model

**XGBoost Classifier** with tuned hyperparameters selected via `GridSearchCV` in the notebook:

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 50 |
| `learning_rate` | 0.1 |
| `gamma` | 1 |
| `scale_pos_weight` | 2 |
| `subsample` | 0.9 |
| `eval_metric` | logloss |

**Best test performance:** Recall = **0.767**, F1 = **0.751**, Accuracy = **0.856**

> Recall is the primary metric because false negatives (missing a churner) are more costly than false positives in a telecom business context.

### 4. API

The FastAPI app in [app/main.py](app/main.py) exposes three endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health message |
| `GET` | `/health` | Health check (used by Docker) |
| `POST` | `/predict` | Returns churn prediction for a customer |

**Example request:**
```json
POST /predict
{
  "age": 45,
  "gender": "Male",
  "married": "Yes",
  "number_of_dependents": 2,
  "number_of_referrals": 3,
  "tenure_in_months": 24,
  "offer": "Offer A",
  "contract": "Month-to-Month",
  "paperless_billing": "Yes",
  "payment_method": "Credit Card",
  "phone_service": "Yes",
  "multiple_lines": "No",
  "avg_monthly_long_distance_charges": 12.5,
  "internet_service": "Yes",
  "internet_type": "Fiber Optic",
  "avg_monthly_gb_download": 25.0,
  "online_security": "No",
  "online_backup": "Yes",
  "device_protection_plan": "No",
  "premium_tech_support": "No",
  "streaming_tv": "Yes",
  "streaming_movies": "Yes",
  "streaming_music": "No",
  "unlimited_data": "Yes",
  "monthly_charge": 85.0,
  "total_charges": 2040.0,
  "total_refunds": 0.0,
  "total_extra_data_charges": 0.0,
  "total_long_distance_charges": 300.0,
  "total_revenue": 2340.0
}
```

**Example response:**
```json
{
  "churn_prediction": 1,
  "churn_label": "Churned"
}
```

---

## Setup & Usage

### Prerequisites

- Python 3.10+
- Source CSVs placed in `data/raw/`

### Install dependencies

```bash
pip install -r requirements.txt
```

### Step 1 — Train the model (run once)

```bash
python3 -m src.pipeline.train_pipeline
```

This saves `artifacts/model.pkl` and `artifacts/preprocessor.pkl`.

### Step 2 — Start the API

```bash
uvicorn app.main:app --reload
```

The API is now live at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

### Run tests

```bash
python3 -m pytest tests/ -v
```

---

## Docker Deployment

```bash
# Build image
docker build -t churn-api .

# Run container (mount artifacts so the trained model is available)
docker run -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts churn-api
```

The container runs as a non-root user and has a built-in `/health` check configured in the `Dockerfile`.

---

## Key Design Decisions

- **Preprocessor saved separately from model** — ensures training and prediction transformations are always identical. If you retrain, both artifacts are regenerated together.
- **Lazy artifact loading** — model and preprocessor are loaded on the first prediction request, not at startup. The API starts cleanly and returns a `503` with a clear message if training hasn't been run yet.
- **`zip_population` is optional** — if not provided in a prediction request, the value is `null` and the median imputer fills it automatically.

----

Here's the full deployment plan:

Step 1 — Launch an EC2 Instance
Go to AWS Console → EC2 → Launch Instance
Choose:
AMI: Amazon Linux 2023
Instance type: t2.micro (free tier)
Key pair: Create a new one, download the .pem file — keep it safe
Under Network settings → Security Group, add these inbound rules:
Type	Port	Source
SSH	22	My IP
Custom TCP	8000	0.0.0.0/0
Click Launch Instance
Step 2 — Connect to EC2

# Fix key permissions (Mac/Linux)
chmod 400 your-key.pem

# SSH in (get your Public IP from EC2 console)
ssh -i your-key.pem ec2-user@<your-ec2-public-ip>
Step 3 — Install Docker on EC2

sudo yum update -y
sudo yum install docker -y
sudo service docker start
sudo usermod -aG docker ec2-user

# Reconnect so the group change takes effect
exit
ssh -i your-key.pem ec2-user@<your-ec2-public-ip>
Step 4 — Upload Your Trained Artifacts
Your model .pkl files are not on GitHub (intentionally). Upload them from your local machine:


# Run this on YOUR LOCAL machine (not EC2)
scp -i your-key.pem artifacts/model.pkl artifacts/preprocessor.pkl \
  ec2-user@<your-ec2-public-ip>:~/artifacts/
If you haven't trained yet, run python3 -m src.pipeline.train_pipeline locally first, then upload.

Step 5 — Clone Repo & Run on EC2

# On EC2
git clone https://github.com/ebanarp/Tele_Churn_Prediction_ML_Model.git
cd Tele_Churn_Prediction_ML_Model

# Move uploaded artifacts into place
mkdir -p artifacts
mv ~/artifacts/*.pkl artifacts/

# Build Docker image
docker build -t churn-api .

# Run container
docker run -d -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts churn-api
Step 6 — Access Your API Publicly

http://<your-ec2-public-ip>:8000
http://<your-ec2-public-ip>:8000/docs    ← Interactive API docs
http://<your-ec2-public-ip>:8000/health  ← Health check
Verify it's running

# Check container is up
docker ps

# Check logs if something's wrong
docker logs <container-id>
One thing to keep in mind: EC2 public IPs reset when you stop and start the instance. If you want a permanent URL, you can assign an Elastic IP from the EC2 console (free while the instance is running).
