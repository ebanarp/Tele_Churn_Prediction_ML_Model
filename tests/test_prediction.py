import pytest
from fastapi.testclient import TestClient

SAMPLE_INPUT = {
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
    "total_revenue": 2340.0,
}


def test_health_endpoint():
    from app.main import app
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_home_endpoint():
    from app.main import app
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_schema_to_model_input_keys():
    from app.schema import ChurnRequest
    req = ChurnRequest(**SAMPLE_INPUT)
    model_input = req.to_model_input()
    # Original column names expected by the preprocessor
    assert "Age" in model_input
    assert "Gender" in model_input
    assert "Customer Status" not in model_input  # target must not be in input
    assert "zip_population" in model_input


def test_schema_optional_fields_defaults():
    from app.schema import ChurnRequest
    data = {**SAMPLE_INPUT, "offer": None, "internet_type": None, "zip_population": None}
    req = ChurnRequest(**data)
    model_input = req.to_model_input()
    assert model_input["Offer"] == "None"
    assert model_input["Internet Type"] == "No Internet"
    assert model_input["zip_population"] is None


def test_predict_endpoint_returns_valid_response_or_503():
    """Predict returns 0 or 1 if model is trained, or 503 if not yet trained."""
    from app.main import app
    client = TestClient(app)
    response = client.post("/predict", json=SAMPLE_INPUT)
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        body = response.json()
        assert body["churn_prediction"] in (0, 1)
        assert body["churn_label"] in ("Churned", "Stayed")


def test_predict_endpoint_invalid_input():
    from app.main import app
    client = TestClient(app)
    response = client.post("/predict", json={"invalid_field": "garbage"})
    assert response.status_code == 422  # Pydantic validation error


def test_yes_no_case_insensitive():
    from app.schema import ChurnRequest
    for value in ["YES", "yes", "yEs", "YeS", "no", "NO", "nO"]:
        data = {**SAMPLE_INPUT, "married": value}
        req = ChurnRequest(**data)
        assert req.married in ("Yes", "No")


def test_categorical_case_insensitive():
    from app.schema import ChurnRequest

    req = ChurnRequest(**{**SAMPLE_INPUT, "gender": "MALE"})
    assert req.gender == "Male"

    req = ChurnRequest(**{**SAMPLE_INPUT, "contract": "month-to-month"})
    assert req.contract == "Month-to-Month"

    req = ChurnRequest(**{**SAMPLE_INPUT, "payment_method": "CREDIT CARD"})
    assert req.payment_method == "Credit Card"

    req = ChurnRequest(**{**SAMPLE_INPUT, "internet_type": "fiber optic"})
    assert req.internet_type == "Fiber Optic"

    req = ChurnRequest(**{**SAMPLE_INPUT, "offer": "offer a"})
    assert req.offer == "Offer A"
