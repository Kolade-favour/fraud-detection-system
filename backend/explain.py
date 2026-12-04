import shap
import numpy as np

def explain_prediction(model, background_data, input_data):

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



