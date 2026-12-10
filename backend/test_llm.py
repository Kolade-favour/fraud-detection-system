from llm_explainer import generate_explanation

sample_data = {

    "prediction": 1,

    "fraud_probability": 0.945,

    "threshold": 0.7,

    "top_features": [

        {
            "feature": "V14",
            "shap_value": 1.82,
            "direction": "toward_fraud"
        },

        {
            "feature": "V4",
            "shap_value": 0.91,
            "direction": "toward_fraud"
        },

        {
            "feature": "V12",
            "shap_value": -0.63,
            "direction": "away_from_fraud"
        }

    ]

}

result = generate_explanation(
    sample_data
)

print(result)

