
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

app = FastAPI(
    title="Fraud Detection API",
    description="Credit Card Fraud Detection System",
    version="1.0"
)

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "fraud_model.pkl")

scaler = joblib.load(BASE_DIR / "scaler.pkl")

feature_columns = joblib.load(
    BASE_DIR / "feature_columns.pkl"
)

from pydantic import BaseModel, Field

class Transaction(BaseModel):

    Time: float = Field(ge=0)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    Amount: float = Field(ge=0)

    