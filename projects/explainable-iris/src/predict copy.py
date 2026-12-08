from pathlib import Path

import joblib
import numpy as np

def main():

    # ============================================================
    # Load Trained Model Artifact
    # ===========================================================

    project_root = Path(__file__).resolve().parents[1] # Kung san naka save ang file and minus (-2) - explainable-iris
    model_path = project_root / "models" / "iris_random_forest.joblib" # ung name ng pag lagyan ng model and model file

    print("Loading Trained Model..") 

    model_artifact = joblib.load(model_path)# Pang load ng model

    #Extract infomration from the model artifact
    model = model_artifact["model"]
    feature_names = model_artifact["feature_names"]
    class_names = model_artifact["class_names"]

    print("Model loaded successfully.")
    print(f"Model: {model}")
    print(f"Features: {feature_names}")
    print(f"Classes: {class_names}")


    # ============================================================
    # New Iris Sample
    # ============================================================

    # Example
    # Sepal Length = 5.1
    # Sepal Width  = 3.5
    # Petal Length = 1.4
    # Petal Width  = 0.2

    sample = np.array([
        [5.1, 3.5, 1.4, 0.2]
    ])

    # ============================================================
    # Make Prediction
    # ============================================================

    prediction = model.predict(sample) # Predict the sample

    predicted_class = prediction[0]
    predicted_name = class_names[predicted_class]

    print("\nPrediction")
    print("=" * 50)

    print(f"Predicted Class: {predicted_class}")
    print(f"Predicted Flower: {predicted_name}")

     # ============================================================
     # Prediction Probability
     # ============================================================

    probabilities = model.predict_proba(sample)[0]

    print("\nPrediction Probabilities")
    print("=" * 50)

    for class_name, probability in zip(class_names, probabilities):
        print(f"{class_name}: {probability:.2%}")

if __name__ == "__main__":
    main()

