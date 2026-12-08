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



    # Assumes this script is inside the src/ folder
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

    print("\nIris Dataset Loaded Successfully.")
    print(f"Number of Samples: {len(X)}")
    print(f"Number of Features: {X.shape[1]}")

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

    predicted_name = class_names[prediction]

    print("\nPrediction")
    print("=" * 50)

    print(f"Predicted Class: {prediction}")
    print(f"Prediction Flower: {predicted_name}")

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


    # Create SHAP Tree Explainer
    shap_explainer = shap.TreeExplainer(model) # ilagay ang trained model sa may shap

    # Calculate SHAP values for the entire Iris dataset
    shap_values = shap_explainer.shap_values(X) # calculates SHAP values. 
    # gamitin ung sa sample test and contains 30 test samples and 4 features

    print("SHAP values calculated successfully.")

    # ------------------------------------------------------------
    # Handle SHAP output format - exists because different SHAP versions can return SHAP values in different formats.
    # ------------------------------------------------------------

    print("\nProcessing SHAP Values...")

    # Different SHAP versions may return different formats.
    # Normalize them into a list:
    # global_shap_values[class_index] = samples x features

     
    if isinstance(shap_values, list):

        # Older SHAP format:
        # list[class][sample][feature]
        # One samples x features array per class

        global_shap_values = [
            np.asarray(class_values)
            for class_values in shap_values
        ]

    else:

        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:

            # Newer SHAP format:
            # samples x features x classes

            global_shap_values = [
                shap_array[:, :, class_index]
                for class_index in range(shap_array.shape[2])
            ]

        elif shap_array.ndim ==2:

            # Single-output format:
            # samples x features

            global_shap_values = [shap_array]

        else:

            raise ValueError(
                f"Unexpected SHAP output shape: {shap_array.shape}"
            )

    # Validate SHAP output dimensions
    for class_values in global_shap_values:

        if class_values.shape !=X.shape:
            raise ValueError(
                "SHAP values do not match the dataset dimensions."
                f"Expected {X.shape}, got {class_values.shape}."
            )

    print("SHAP values processed successfully.")

    # Select SHAP values for the predicted class
    if prediction <len(global_shap_values):

        sample_shap_values = (
            global_shap_values[prediction][sample_index]
        )

    else:

        raise ValueError(
            "Predicted class does not match available SHAP Outputs."
        )

    # ============================================================
    # GET SHAP BASE VALUE FOR THE PREDICTED CLASS
    # ============================================================

    expected_values = shap_explainer.expected_value

    if isinstance(expected_values,(list, tuple)):

        selected_base_value = expected_values[prediction]

    else:

        expected_array = np.asarray(expected_values)

        if expected_array.ndim == 0:

            selected_base_value = expected_array.item()

        elif expected_array.size == 1:

            selected_base_value = expected_array.reshape(-1)[0]

        else:

            selected_base_value = expected_array.reshape(-1)[prediction]

    selected_base_value = float(selected_base_value)

    print(f"\nSHAP Base Value: {selected_base_value:.6f}")

    # ============================================================
    # DISPLAY LOCAL SHAP FEATURE CONTRIBUTIONS
    # ============================================================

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
        f"{predicted_name}"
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

    # ===========================================================
    # SHAP WATERFALL PLOT
    # ===========================================================

    print("\nCreating SHAP Waterfall Plot...")

    waterfall_explanation = shap.Explanation(
        values=sample_shap_values,
        base_values=selected_base_value,
        data=sample,
        feature_names=feature_names
    )

    plt.figure(figsize=(10,6))

    shap.plots.waterfall(
        waterfall_explanation,
        max_display=len(feature_names),
        show=False
    )

    waterfall_path = (
        figures_dir / "SHAP_waterfall.png"
    )

    plt.savefig(
        waterfall_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nSHAP Waterfall graph saved to:")
    print(waterfall_path)

    plt.show()
    plt.close()

    # ============================================================
    # GLOBAL SHAP SUMMARY / BEESWARM PLOTS
    # ============================================================

    print("\n" + "=" * 65)
    print("GLOBAL SHAP SUMMARY/BEESWARM")
    print("=" * 65)

    print("\nGenerating GLOBAL SHAP Beeswarm Plots...")

    # Store generated global SHAP graph paths
    global_shap_paths = []

    # Generate one global beeswarm plot per class
    for class_index, class_shap_values in enumerate(
        global_shap_values
    ):

        class_name = class_names[class_index]

        print(f"Generating SHAP Plot for {class_name}...")

        # Generate global SHAP summary / beeswarm plot
        shap.summary_plot(
            class_shap_values,
            X,
            feature_names=feature_names,
            show=False
        )

        plt.title(
            f"Global SHAP Beeswarm - {class_name}"
        )

        plt.tight_layout()


        # Save graph
        global_shap_path = (
            figures_dir /
            f"GLOBAL_SHAP_Beeswarm_{class_name}.png"
        )

        plt.savefig(
            global_shap_path,
            dpi=300,
            bbox_inches="tight"
        )

        global_shap_paths.append(global_shap_path)

        print("Global SHAP graph saved to:")
        print(global_shap_path)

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
        f"{predicted_name}"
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
    plt.close(lime_figure)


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
    print(f"3. {waterfall_path}")

    for index, path in enumerate(global_shap_paths, start=4):
        print(f"{index}.{path}")


    print(f"{len(global_shap_paths) +4}. {lime_path}")

if __name__ == "__main__":
    main()



















