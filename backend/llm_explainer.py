import os
import requests
import json
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")

BASE_URL = os.getenv("LLM_BASE_URL")

MODEL = os.getenv("LLM_MODEL")

TIMEOUT = int(os.getenv("LLM_TIMEOUT", "20"))

def validate_llm_config():

    if not API_KEY:
        raise ValueError("LLM API key is missing")

    if not BASE_URL:
        raise ValueError("LLM API endpoint is missing")

    if not MODEL:
        raise ValueError("LLM model is not configured")



def validate_explanation_data(data):

    if data["prediction"] not in [0, 1]:

        raise ValueError(
            "Prediction must be 0 or 1"
        )

    probability = data["fraud_probability"]

    if not 0 <= probability <= 1:

        raise ValueError(
            "Probability must be between 0 and 1"
        )

    if len(data["top_features"]) > 5:

        raise ValueError(
            "Maximum of five features allowed"
        )

    for feature in data["top_features"]:

        if feature["direction"] not in [
            "toward_fraud",
            "away_from_fraud",
            "neutral"
        ]:

            raise ValueError(
                "Invalid SHAP contribution direction"
            )

    return True

#System prompts and user prompts are designed to guide the LLM in generating
#clear and accurate explanations of the model's predictions based on SHAP values.
def build_system_prompt():

    return """
    You are an AI assistant responsible for explaining
    the outputs of a machine learning-based credit card
    fraud detection system.

    Your responsibility is to translate structured
    SHAP feature contributions into clear explanations
    for non-technical users.

    STRICT RULES:

    1. The machine learning model is solely responsible
       for determining the transaction classification.

    2. You must never independently classify a
       transaction as fraudulent or legitimate.

    3. You must never change, override or challenge
       the supplied prediction.

    4. Explain only the information provided in the
       structured input.

    5. Never invent the real-world meaning of
       anonymised features such as V1, V2, V14, etc.

    6. Explain whether a feature pushed the model
       towards or away from the fraud classification.

    7. Do not interpret SHAP values as percentages
       unless the supplied output scale explicitly
       supports that interpretation.

    8. Do not invent transaction history, customer
       behaviour, geographical information or motives.

    9. Use clear, concise and professional language.

    10. Clearly distinguish model predictions from
        confirmed fraud.

    Your explanation should generally be between
    two and four sentences.
    """


def build_user_prompt(explanation_data):

    return f"""
    Explain the following machine learning result.

    Structured analysis:

    {json.dumps(explanation_data, indent=2)}

    Your explanation should:

    1. State the model's classification.
    2. Explain the estimated fraud probability.
    3. Identify the strongest contributing features.
    4. Explain which features pushed the prediction
       towards or away from fraud.
    5. Avoid unsupported interpretations.

    Return only the natural-language explanation.
    """


def call_llm(system_prompt, user_prompt):

    validate_llm_config()

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {

        "model": MODEL,

        "messages": [

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": user_prompt
            }

        ],

        "temperature": 0.2,

        "max_tokens": 200

    }

    response = requests.post(

        BASE_URL,

        headers=headers,

        json=payload,

        timeout=TIMEOUT

    )

    response.raise_for_status()

    result = response.json()

    explanation = (
        result["choices"][0]
        ["message"]["content"]
    )

    if not isinstance(explanation, str):
        raise ValueError("Invalid LLM response")

    explanation = explanation.strip()

    if not explanation:
        raise ValueError("Empty LLM explanation")

    return explanation




def generate_explanation(explanation_data):

    try:

        system_prompt = build_system_prompt()

        user_prompt = build_user_prompt(
            explanation_data
        )

        explanation = call_llm(
            system_prompt,
            user_prompt
        )

        return {
            "explanation": explanation,
            "status": "success"
        }

    except Exception as e:
        print(f"Groq Error: {type(e).__name__} - {e}")
        logger.exception("LLM explanation generation failed")
        
        return {
            "explanation": (
                "A natural-language explanation is "
                "temporarily unavailable. The model's "
                "prediction and SHAP feature contributions "
                "remain available."
            ),

            "status": "fallback"
        }

