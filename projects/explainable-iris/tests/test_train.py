from src import train

def test_train_creates_model_artifact(monkeypatch):

    saved_artifacts = {}

    # Intercept joblib.dump so the actual model file
    # is not overwritten during testing.
    def fake_dump(artifact, model_path):

        saved_artifacts["artifact"] = artifact
        saved_artifacts["path"] = model_path

    monkeypatch.setattr(
        train.joblib,
        "dump",
        fake_dump
    )

    # Execute the actual training script.
    train.main()

    artifact = saved_artifacts["artifact"]
    model = artifact["model"]

    # Check artifact structure.
    assert "model" in artifact
    assert "feature_names" in artifact
    assert "class_names" in artifact
    assert "n_estimators" in artifact
    assert "random_state" in artifact

    # Check model configuration.
    assert model.n_estimators == 100
    assert model.random_state == 42

    # Check dataset information.
    assert len(artifact["feature_names"]) == 4
    assert len(artifact["class_names"]) == 3

    # Check trained model.
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")
    assert hasattr(model, "feature_importances_")




