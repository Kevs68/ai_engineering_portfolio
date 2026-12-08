import numpy as np
import shap

from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

def create_test_model():

    iris = load_iris()

    X = iris.data
    y = iris.target

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model, X, iris.feature_names, iris.target_names

def test_shap_explanation():

    model, X, feature_names, class_names = create_test_model()

    # Create SHAP TreeExplainer.
    shap_explainer = shap.TreeExplainer(model)

    # Calculate SHAP values for the Iris dataset.
    shap_values = shap_explainer.shap_values(X)

    # Check SHAP output.
    if isinstance(shap_values, list):

        # Older SHAP format:
        # One array per class.
        assert len(shap_values) == len(class_names)

        for class_values in shap_values:
            assert class_values.shape == X.shape

    else:

        # Newer SHAP format
        shap_array = np.asarray(shap_values)

        assert shap_array.shape[0] == X.shape[0]
        assert shap_array.shape[1] == X.shape[1]

        if shap_array.ndim == 3:
            assert shap_array.shape[2] == len(class_names)

        elif shap_array.ndim == 2:
            assert shap_array.shape == X.shape

def test_lime_explanation():

    model, X, feature_names, class_names = create_test_model()

    # Create LIME explainer.
    lime_explainer = LimeTabularExplainer(
        X,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    # Select the first Iris sample.
    sample = X[0]

    # Generate LIME explanation.
    lime_explanation = lime_explainer.explain_instance(
        sample,
        model.predict_proba,
        num_features=len(feature_names)
    )

    contributions = lime_explanation.as_list()

    # Check that LIME generated feature contributions.
    assert len(contributions) >0
    assert len(contributions) <=len(feature_names)

    for feature, contribution in contributions:
        assert isinstance(feature, str)
        assert np.isfinite(contribution)