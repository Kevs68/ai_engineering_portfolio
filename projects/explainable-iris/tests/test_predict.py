import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

from src import predict

def create_test_artifact():

    iris = load_iris()

    X = iris.data
    y = iris.target

    model = RandomForestClassifier(
        n_estimators=100,
        random_state = 42
    )

    model.fit(X,y)

    return {
        "model": model,
        "feature_names": iris.feature_names,
        "class_names": iris.target_names,
        "n_estimators": 100,
        "random_state": 42
    }

def test_prediction_output(monkeypatch, capsys):

    artifact = create_test_artifact()

    # Return our test model instead of loading
    # the actual model file.
    monkeypatch.setattr(
        predict.joblib,
        "load",
        lambda path: artifact
    )

    # Run the actual prediction script.
    predict.main()

    captured = capsys.readouterr()

    # Check printed prediction results.
    assert "Model loaded successfully." in captured.out
    assert "Predicted Class:" in captured.out
    assert "Predicted Flower:" in captured.out
    assert "Prediction Probabilities" in captured.out

    # Independently verify the sample prediction
    sample = np.array([
        [5.1, 3.5, 1.4, 0.2]
    ])

    model = artifact["model"]

    prediction = model.predict(sample)
    probabilities = model.predict_proba(sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1, 2]

    assert probabilities.shape == (1, 3)

    # Probabilities should total approximately 1.
    assert np.isclose(
        probabilities.sum(),
        1.0
    )