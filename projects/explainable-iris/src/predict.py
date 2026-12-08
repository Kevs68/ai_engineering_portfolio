from pathlib import Path

import joblib
import numpy as np
import time

# Input Validation

def validate_input(sample):

    # Check if there are exactly four measurements
    if len(sample) !=4:
        raise ValueError(
            "Invalid Input. Please provide exactly four measurements"
        )
    
    # Check if all measurements are numerical
    try:
        sample = [float(value) for value in sample]

    except (ValueError, TypeError):
        raise ValueError(
            "Invalid Input. Measurements must be valid numbers."
        )
    
    # Check for NaN or infinite values
    if not np.all(np.isfinite(sample)):
        raise ValueError(
            "Invalid Input. Measurements must be valid numbers."
        )
    
    return np.array([sample])

# MAIN FUNCTION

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

    raw_sample = [5.1, 3.5, 1.4, 0.2]

    # Validate input before prediction

    sample = validate_input(raw_sample)

    print("\nInput Validation Successful.")
    print(f"Input Measurements: {sample}")

    # ========================================================
    # MAKE PREDICTION
    # ========================================================

    # Start measuring prediction time.
    start_time = time.perf_counter()

    # Predict the Iris flower class.
    prediction = model.predict(sample)

    # Stop measuring prediction time.
    end_time = time.perf_counter()

    # Calculate prediction latency.
    prediction_latency = end_time - start_time

    # Extract predicted class and flower name.
    predicted_class = prediction[0]
    predicted_name = class_names[predicted_class]

    print("\nPrediction")
    print("=" * 50)

    print(f"Predicted Class: {predicted_class}")
    print(f"Predicted Flower: {predicted_name}")

    # ========================================================
    # PREDICTION LATENCY
    # ========================================================

    print("\nPrediction Performance")
    print("=" * 50)

    print(
        f"Prediction Latency: "
        f"{prediction_latency * 1000:.4f} miliseconds"
    )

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

