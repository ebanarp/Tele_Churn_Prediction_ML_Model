from pydantic import BaseModel, Field, field_validator
from typing import Optional

# Lookup maps for case-insensitive normalization of categorical fields
_GENDER_MAP = {v.lower(): v for v in ['Male', 'Female']}
_OFFER_MAP = {v.lower(): v for v in ['Offer A', 'Offer B', 'Offer C', 'Offer D', 'Offer E', 'None']}
_INTERNET_TYPE_MAP = {v.lower(): v for v in ['DSL', 'Fiber Optic', 'Cable', 'No Internet']}
_CONTRACT_MAP = {v.lower(): v for v in ['Month-to-Month', 'One Year', 'Two Year']}
_PAYMENT_MAP = {v.lower(): v for v in ['Bank Withdrawal', 'Credit Card', 'Mailed Check']}


class ChurnRequest(BaseModel):
    # Demographics
    age: int = Field(..., ge=0, le=120, description="Customer age")
    gender: str = Field(..., description="Male or Female")
    married: str = Field(..., description="Yes or No")
    number_of_dependents: int = Field(..., ge=0)
    number_of_referrals: int = Field(..., ge=0)

    # Account info
    tenure_in_months: int = Field(..., ge=0)
    offer: Optional[str] = Field(None, description="Offer A, Offer B, Offer C, Offer D, Offer E, or None")
    contract: str = Field(..., description="Month-to-Month, One Year, or Two Year")
    paperless_billing: str = Field(..., description="Yes or No")
    payment_method: str = Field(..., description="Bank Withdrawal, Credit Card, or Mailed Check")

    # Phone services
    phone_service: str = Field(..., description="Yes or No")
    multiple_lines: str = Field(..., description="Yes or No")
    avg_monthly_long_distance_charges: float = Field(..., ge=0)

    # Internet services
    internet_service: str = Field(..., description="Yes or No")
    internet_type: Optional[str] = Field(None, description="DSL, Fiber Optic, Cable, or No Internet")
    avg_monthly_gb_download: float = Field(..., ge=0)
    online_security: str = Field(..., description="Yes or No")
    online_backup: str = Field(..., description="Yes or No")
    device_protection_plan: str = Field(..., description="Yes or No")
    premium_tech_support: str = Field(..., description="Yes or No")
    streaming_tv: str = Field(..., description="Yes or No")
    streaming_movies: str = Field(..., description="Yes or No")
    streaming_music: str = Field(..., description="Yes or No")
    unlimited_data: str = Field(..., description="Yes or No")

    # Charges
    monthly_charge: float = Field(..., ge=0)
    total_charges: float = Field(..., ge=0)
    total_refunds: float = Field(0.0, ge=0)
    total_extra_data_charges: float = Field(0.0, ge=0)
    total_long_distance_charges: float = Field(0.0, ge=0)
    total_revenue: float = Field(..., ge=0)

    # Optional geographic enrichment
    zip_population: Optional[float] = Field(None, description="Population of customer's zip code")

    # --- Validators ---

    @field_validator(
        'married', 'phone_service', 'multiple_lines', 'internet_service',
        'online_security', 'online_backup', 'device_protection_plan',
        'premium_tech_support', 'streaming_tv', 'streaming_movies',
        'streaming_music', 'unlimited_data', 'paperless_billing',
        mode='before',
    )
    @classmethod
    def normalize_yes_no(cls, v):
        if isinstance(v, str):
            normalized = v.strip().capitalize()  # YES → Yes, yes → Yes, yEs → Yes
            if normalized not in ('Yes', 'No'):
                raise ValueError(f"Must be 'Yes' or 'No' (case-insensitive), got '{v}'")
            return normalized
        return v

    @field_validator('gender', mode='before')
    @classmethod
    def normalize_gender(cls, v):
        if isinstance(v, str):
            normalized = _GENDER_MAP.get(v.strip().lower())
            if normalized is None:
                raise ValueError(f"Must be one of {list(_GENDER_MAP.values())}, got '{v}'")
            return normalized
        return v

    @field_validator('offer', mode='before')
    @classmethod
    def normalize_offer(cls, v):
        if isinstance(v, str):
            normalized = _OFFER_MAP.get(v.strip().lower())
            if normalized is None:
                raise ValueError(f"Must be one of {list(_OFFER_MAP.values())}, got '{v}'")
            return normalized
        return v

    @field_validator('internet_type', mode='before')
    @classmethod
    def normalize_internet_type(cls, v):
        if isinstance(v, str):
            normalized = _INTERNET_TYPE_MAP.get(v.strip().lower())
            if normalized is None:
                raise ValueError(f"Must be one of {list(_INTERNET_TYPE_MAP.values())}, got '{v}'")
            return normalized
        return v

    @field_validator('contract', mode='before')
    @classmethod
    def normalize_contract(cls, v):
        if isinstance(v, str):
            normalized = _CONTRACT_MAP.get(v.strip().lower())
            if normalized is None:
                raise ValueError(f"Must be one of {list(_CONTRACT_MAP.values())}, got '{v}'")
            return normalized
        return v

    @field_validator('payment_method', mode='before')
    @classmethod
    def normalize_payment_method(cls, v):
        if isinstance(v, str):
            normalized = _PAYMENT_MAP.get(v.strip().lower())
            if normalized is None:
                raise ValueError(f"Must be one of {list(_PAYMENT_MAP.values())}, got '{v}'")
            return normalized
        return v

    def to_model_input(self) -> dict:
        """Map snake_case API fields to original dataset column names for the preprocessor."""
        return {
            'Age': self.age,
            'Gender': self.gender,
            'Married': self.married,
            'Number of Dependents': self.number_of_dependents,
            'Number of Referrals': self.number_of_referrals,
            'Tenure in Months': self.tenure_in_months,
            'Offer': self.offer or 'None',
            'Contract': self.contract,
            'Paperless Billing': self.paperless_billing,
            'Payment Method': self.payment_method,
            'Phone Service': self.phone_service,
            'Multiple Lines': self.multiple_lines,
            'Avg Monthly Long Distance Charges': self.avg_monthly_long_distance_charges,
            'Internet Service': self.internet_service,
            'Internet Type': self.internet_type or 'No Internet',
            'Avg Monthly GB Download': self.avg_monthly_gb_download,
            'Online Security': self.online_security,
            'Online Backup': self.online_backup,
            'Device Protection Plan': self.device_protection_plan,
            'Premium Tech Support': self.premium_tech_support,
            'Streaming TV': self.streaming_tv,
            'Streaming Movies': self.streaming_movies,
            'Streaming Music': self.streaming_music,
            'Unlimited Data': self.unlimited_data,
            'Monthly Charge': self.monthly_charge,
            'Total Charges': self.total_charges,
            'Total Refunds': self.total_refunds,
            'Total Extra Data Charges': self.total_extra_data_charges,
            'Total Long Distance Charges': self.total_long_distance_charges,
            'Total Revenue': self.total_revenue,
            'zip_population': self.zip_population,
        }
