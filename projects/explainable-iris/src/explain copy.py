from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_iris

def main():

    # ============================================================
    # # Load Trained Model Artifact
    # ============================================================

    project_root = Path(__file__).resolve().parents[1] #Kung san naka save ang file and minus (-2) - explainable-iris
    model_path = project_root /  "models" / "iris_random_forest.joblib" # ung name ng pag lagyan ng model and model file

    # Folder where explanation figures will be saved
    figures_dir = project_root/ "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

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
    # FEATURE IMPORTANCE
    # ============================================================

    print("\n" + "=" * 65)
    print("FEATURE IMPORTANCE")
    print("=" * 65)

    # Get feature importance from Random Forest
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance: ")
    print(importance_df.to_string(index=False))

    #Create Graph
    plt.figure(figsize=(10, 5))

    plt.bar(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    plt.title("Random Forest Feature Importance")
    plt.xlabel("Feature")
    plt.ylabel("Importance")

    plt.xticks(rotation=20)
    plt.tight_layout()

    # Save graph
    feature_importance_path = (
        figures_dir / "FEATURE_IMPORTANCE.png"
    )

    plt.savefig(
        feature_importance_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nFeature Importance saved graph to:")
    print(feature_importance_path)

    plt.show()
    plt.close()

    # ============================================================
    # SHAP EXPLAINABILITY
    # ============================================================

    print("\n" + "=" * 65)
    print("SHAP Explainability")
    print("=" * 65)

    print("\nCalculating SHAP Values...")

    shap_explainer = shap.TreeExplainer(model) # ilagay ang trained model sa may shap

    shap_values = shap_explainer.shap_values(X) # calculates SHAP values. 
    # gamitin ung sa sample test and contains 30 test samples and 4 features

    print("SHAP values calculated successfully.")

    # ------------------------------------------------------------
    # Handle SHAP output format - exists because different SHAP versions can return SHAP values in different formats.
    # ------------------------------------------------------------

    if isinstance(shap_values, list):

        # Older SHAP format:
        # list[class][sample][feature]

        sample_shap_values = shap_values[prediction][sample_index]
        # Get the SHAP values for the predicted class and selected sample.
    
    else:

        # Newer SHAP format may return:
        # samples x features x classes

        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3: # converts the result to a NumPy array.

            # sample x feature x class
            sample_shap_values = shap_array[
                sample_index,
                :,
                prediction
            ]
            # selected sample
            # all features
            # predicted class

        elif shap_array.ndim == 2:

            sample_shap_values = shap_array[
                sample_index
            ]
            # selected sample

        else:
            sample_shap_values = shap_array
            # as is

        # ------------------------------------------------------------
        # Display SHAP Feature Contributions
        # ------------------------------------------------------------

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": sample_shap_values # output ng shap values for each feature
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
    # LOCAL SHAP GRAPH
    # ============================================================

    print("\nCreating Local SHAP graph...")

    plt.figure(figsize=(10,5))

    plt.barh(
        shap_df["Feature"],
        shap_df["SHAP Value"]
    )

    plt.axvline(
        x=0,
        linewidth=1
    )

    plt.title(
        f"Local SHAP Explanation - "
        f"{class_names[prediction]}"
    )

    plt.xlabel("SHAP Value")
    plt.ylabel("Feature")

    plt.tight_layout()

    # Save SHAP graph
    shap_path = (
        figures_dir / "LOCAL_SHAP_Explanation.png"
    )

    plt.savefig(
        shap_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Local SHAP saved graph to:")
    print(shap_path)

    plt.show()
    plt.close()

    # ============================================================
    # LIME EXPLAINABILITY
    # ============================================================

    print("\n" + "=" * 65)
    print("LIME EXPLAINABILITY")
    print("=" * 65)

    print("\nCreating LIME Explainer...")

#"Here is the training data, here are the feature names and class names, my model performs classification, and I want LIME to explain individual predictions."
    lime_explainer = LimeTabularExplainer(
        X,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )


    print("Generating LIME Expiration...")


#"Explain why the model made this prediction for this particular flower."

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

    # ============================================================
    # LIME GRAPH
    # ============================================================

    print("\nCreating LIME Graph...")

    lime_figure = lime_explanation.as_pyplot_figure()

    lime_figure.set_size_inches(10, 5)

    lime_figure.suptitle(
        f"LIME Explanation  - "
        f"{class_names[prediction]}"
    )

    lime_figure.tight_layout()

    # Save LIME Graph
    lime_path = (
        figures_dir / "LIME_explanation.png"
    )

    lime_figure.savefig(
        lime_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"LIME graph saved to:")
    print(lime_path)

    plt.show()
    plt.close()


    print("\nExplainability analysis completed successfully.")

    # ============================================================
    # COMPLETED
    # ============================================================

    print("\n" + "=" * 65)
    print("EXPLAINABILITY ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nGenerated figures:")

    print(f"1. {feature_importance_path}")
    print(f"2. {shap_path}")
    print(f"3. {lime_path}")

if __name__ == "__main__":
    main()




















