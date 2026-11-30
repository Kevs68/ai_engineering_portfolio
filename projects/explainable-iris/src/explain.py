from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_iris

def main():

    # ============================================================
    # # Load Trained Model Artifact
    # ============================================================

    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root /  "models" / "iris_random_forest.joblib"

    print("Loading Trained Model...")

    model_artifact = joblib.load(model_path)

    # Extract information from the artifact
    model = model_artifact["model"]
    feature_names = model_artifact["feature_names"]
    class_names = model_artifact["class_names"]

    print("Model loaded successfully.")
    print(f"Features: {feature_names}")
    print(f"Classes: {class_names}")

    # ============================================================
    # Load Iris Dataset
    # ============================================================

    iris = load_iris()

    X = iris.data
    y = iris.target

    # ============================================================
    # Select Sample to Explain
    # ============================================================

    sample_index = 0

    sample = X[sample_index]
    actual_class = y[sample_index]

    print("\nSample to Explain")
    print("=" * 50)

    print(f"Sample Index: {sample_index}")
    print(f"Actual Class: {class_names[actual_class]}")

    print("\nInput Features:")
    
    for feature_name, value in zip(feature_names, sample):
        print(f"{feature_name}: {value}")

    # Convert sample to 2D format for prediction
    sample_2d = sample.reshape(1, -1)

    # ============================================================
    # Model Prediction
    # ============================================================

    prediction = model.predict(sample_2d)[0]
    probabilities = model.predict_proba(sample_2d)[0]

    print("\nPrediction")
    print("=" * 50)

    print(f"Predicted Class: {prediction}")
    print(f"Prediction Flower: {class_names[prediction]}")

    print("\nPrediction Probabilites:")

    for class_name, probability in zip(class_names, probabilities):
        print(f"{class_name}: {probability:.2%}")

    # ============================================================
    # SHAP EXPLAINABILITY
    # ============================================================

    print("\n" + "=" * 65)
    print("SHAP Explainability")
    print("=" * 65)

    print("\nCalculating SHAP Values...")

    shap_explainer = shap.TreeExplainer(model)

    shap_values = shap_explainer.shap_values(X)

    print("SHAP values calculated successfully.")

    # ------------------------------------------------------------
    # Handle SHAP output format
    # ------------------------------------------------------------

    if isinstance(shap_values, list):

        # Older SHAP format:
        # list[class][sample][feature]

        sample_shap_values = shap_values[prediction][sample_index]
    
    else:

        # Newer SHAP format may return:
        # samples x features x classes

        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:

            # sample x feature x class
            sample_shap_values = shap_array[
                sample_index,
                :,
                prediction
            ]

        elif shap_array.ndim == 2:

            sample_shap_values = shap_array[
                sample_index
            ]

        else:
            sample_shap_values = shap_array

        # ------------------------------------------------------------
        # Display SHAP Feature Contributions
        # ------------------------------------------------------------

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": sample_shap_values
    })

    shap_df["Absolute SHAP"] = shap_df["SHAP Value"].abs()

    shap_df = shap_df.sort_values(
        by="Absolute SHAP",
        ascending=False
    )

    print("\nSHAP Feature Contributions:")
    print(
        shap_df[
            ["Feature", "SHAP Value"]
        ].to_string(index=False)
    )

    # ============================================================
    # LIME EXPLAINABILITY
    # ============================================================

    print("\n" + "=" * 65)
    print("LIME EXPLAINABILITY")
    print("=" * 65)

    print("\nCreating LIME Explainer...")

    lime_explainer = LimeTabularExplainer(
        X,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    print("Generating LIME Expiration...")

    lime_explanation = lime_explainer.explain_instance(
        sample,
        model.predict_proba,
        num_features=len(feature_names)
    )

    print("\nLIME Feature Contributions:")
    print("=" * 50)

    for feature, contribution in lime_explanation.as_list():

        print(
            f"{feature}: "
            f"{contribution:.4f}"
        )

    print("\nExplainability analysis completed successfully.")

if __name__ == "__main__":
    main()




















