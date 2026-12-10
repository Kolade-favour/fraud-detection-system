import traceback
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from llm_explainer import generate_explanation
from explain import explain_prediction, format_top_features, build_explanation_payload
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Fraud Detection API",
    description="Credit Card Fraud Detection System",
    version="1.0"
)



#FASTAPI CORSMiddleware implementation in an attempt to fix the CORS issue when connecting to the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to specific origins in production
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "fraud_model.pkl")

scaler = joblib.load(BASE_DIR / "scaler.pkl")

feature_columns = joblib.load(
    BASE_DIR / "feature_columns.pkl"
)

feature_names = list(feature_columns)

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
    
def preprocess_transaction(transaction):

    data = transaction.model_dump()

    df = pd.DataFrame([data])

    df = df[feature_columns]

    df[["Amount", "Time"]] = scaler.transform(
        df[["Amount", "Time"]]
    )

    return df

    
def preprocess_transaction(transaction):

    data = transaction.model_dump()

    df = pd.DataFrame([data])

    df = df[feature_columns]

    df[["Amount", "Time"]] = scaler.transform(
        df[["Amount", "Time"]]
    )

    return df


def predict_transaction(processed_data):

    prediction = int(
        model.predict(processed_data)[0]
    )

    probability = float(
        model.predict_proba(processed_data)[0][1]
    )

    return prediction, probability

@app.get("/")
def home():

    return {
        "message": "Fraud Detection API is running"
    }

@app.post("/predict")
def predict(transaction: Transaction):

    try:

        processed_data = preprocess_transaction(
            transaction
        )
        # Ignore the old 0.5-threshold prediction and recalculate using 0.7

        _, probability = predict_transaction(
            processed_data
        )
        threshold = 0.7
        prediction = int(probability >= threshold)

        shap_values = explain_prediction(
            model,
            None,
            processed_data,
        )

        explanation_data = build_explanation_payload(
            prediction=prediction,
            probability=probability,
            feature_names=feature_names,
            shap_values=shap_values,
            threshold=threshold,
        )
        #try except block just in case the llm API happens to
        #  be down or the request fails for some reason. This will prevent the entire API from crashing and allow the user to still get a prediction and explanation data, even if the LLM explanation fails.
        
        #Now I'm imputing a superseeding if/else statemnt to prevent 
        # 429 too many requests errors by ensuring only fraudulent transactions are fed into My select API

        
        if prediction == 1:
            try:
                llm_result = generate_explanation(
                                    explanation_data)
            except Exception as e:
                print(f"LLM explanation generation failed: {e}")
                llm_result = {f"Could not generate explanation: {str(e)}"
                        }
        else:
            llm_result = "Transaction classified as legitimate; detailed LLM explanation skipped."        

        
        if isinstance(llm_result, dict):
           explanation_data["explanation"] = (
               llm_result.get("explanation")
               or llm_result.get("reasoning")
               or str(llm_result)
            )  
        else:
            explanation_data["explanation"] = llm_result   

        return explanation_data

    except Exception as e:
        print(e)
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Prediction could not be completed: {str(e)}"
        )
 
