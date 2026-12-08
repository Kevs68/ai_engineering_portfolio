# System Architecture

## Project Overview

The Explainable Iris Classifier is a machine learning
application that uses a Random Forest classifier to 
predict Iris flower species.

The project integrates SHAP and LIME to provide
model interpretability and explain individual
predictions.

## Architecture Components

### 1. Data Layer
- Iris Dataset
- Feature Loading
- Train/Test Split

### 2. Model Training
- Random Forest Classifier
- Model Training
- Model Evaluation
- Confusion Matrix
- Feature Importance

### 3. Model Artifact
- iris_random_forest.joblib
- Stores the trained model
- Stores feature names and class names

### 4. Prediction Module
- Loads the trained model
- Generates predictions
- Calculates prediction probabilities

### 5. Explainability Module
- SHAP Global Explainability
- SHAP Local Explainability
- SHAP Waterfall Plot
- LIME Explanation

### 6. Deployment Layer
- Streamlit Application
- Interactive predictions
- Prediction probabilities
- SHAP and LIME visualizations

## Architecture Diagram

![System Architecture][architecture.png]

## System Architecture

![Explainable Iris Classifier Architecture](docs/architecture.png)


