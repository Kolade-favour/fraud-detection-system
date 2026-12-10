import shap
import numpy as np

def explain_prediction(model, background_data, input_data):
    if background_data is None:
        explainer = shap.Explainer(model)
    else:    
        explainer = shap.Explainer(
        model,
        background_data
    )

    shap_values = explainer(input_data)

    return shap_values
    values = shap_values.values

    feature_contributions = sorted(
        zip(feature_names, shap_values_for_fraud),
        key=lambda x: abs(x[1]),
        reverse=True
)

    top_features = feature_contributions[:5]

#Code might break here because I'm not certain the SHAP values will be 
#configured in the same format with identical dimensionality to the fraud class model output

def format_top_features(
    feature_names,
    shap_values,
    top_n=5
):

    contributions = []

    for feature, value in zip(
        feature_names,
        shap_values
    ):

        value = float(value)

        contributions.append({

            "feature": feature,

            "shap_value": value,

            "direction": (
                "toward_fraud"
                if value > 0
                else "away_from_fraud"
                if value < 0
                else "neutral"
            )

        })

    contributions.sort(
        key=lambda x: abs(x["shap_value"]),
        reverse=True
    )

    return contributions[:top_n]
    
#excercise caution with this as well. Reexamine the main.py file to check for code requiring an assumed defaukt threshold of 0.5 to run. 0.7 is the optimal threshold, but correct o.5 selected threshold later to 0.7 in the explanation_data dictionary


def build_explanation_payload(
    prediction,
    probability,
    feature_names,
    shap_values,
    threshold=0.7,
):
    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "threshold": float(threshold),
        "top_features": format_top_features(
            feature_names,
            shap_values[0].values,
        ),
    }

