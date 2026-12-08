# Yung old code ng train py nasa downloads, nasa train.txt
# Imports

from pathlib import Path

import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def main():

    # Load the Iris Dataset

    iris = load_iris() #1

    X = iris.data
    y = iris.target

    feature_names = iris.feature_names
    class_names = iris.target_names

    print("Iris Dataset Loaded.")
    print(f"Samples: {len(X)}")
    print(f"Features: {feature_names}")
    print(f"Classes: {class_names}")

    # Train/Test Split (Split Dataset) #2

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Training Samples: {len(X_train)}")
    print(f"Testing Samples:  {len(X_test)}")

    # Create Model #3

    n_estimators=100
    random_state=42

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state    
    )
    
    # Train Random Forest lagay ung ang X_train, y_train

    print("\nTraining Random Forest...")
    
    model.fit(X_train, y_train)

    print("Training completed.")
    
    # Evaluate Model
    
    y_pred = model.predict(X_test) # Predict ang 1st test -- X test
    
    accuracy = accuracy_score(y_test, y_pred) #4 - Magkasama ang X test and Y test
    
    print(f"\nAccuracy: {accuracy:.2%}")

    print(f"\nClassification Report:") #5
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            zero_division=0
        )
    )

    # Save the Trained Model

    project_root = Path(__file__).resolve().parents[1] # Kung san naka save ang file and minus (-2) - explainable-iris
    model_dir = project_root / "models" # Gawa folder kung saan naka save ang model

    """
    model_dir = Path("models") # depends on your current terminal directory 
    but the above always go to below:

    src/train.py
    ↓
    parents[1]
    ↓
    explainable-iris-ml/
    ↓
    models/

    explainable-iris-ml/models/iris_random_forest.joblib
    """

    #Directory maker
    
    model_dir.mkdir(parents=True, exist_ok=True) # If exist or hindi
    
    model_path = model_dir / "iris_random_forest.joblib" # Exact file name ng model and whole path naka show

    model_artifact = {
        "model": model,
        "feature_names": feature_names,
        "class_names": class_names,
        "n_estimators": n_estimators,
        "random_state": random_state
    }
        
    joblib.dump(model_artifact, model_path) # Pang execute para ilagay ang model sa may file name and path
    
    print("\nModel Artifact Saved Successfully.")
    print(f"Model Path: {model_path}")
    print("Training completed successfully.")


if __name__ == "__main__":
    main()

