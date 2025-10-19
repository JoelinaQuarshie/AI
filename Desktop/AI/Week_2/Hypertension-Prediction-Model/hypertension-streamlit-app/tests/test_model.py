import pytest
import pandas as pd
from src.model import LogisticRegressionModel

def test_model_training_and_prediction():
    # Load sample data
    data = pd.read_csv("data/Hypertension-risk-model-main.csv").dropna()
    X = data.drop("Risk", axis=1)
    y = data["Risk"]

    # Initialize the model
    model = LogisticRegressionModel()

    # Train the model
    model.train(X, y)

    # Make predictions
    predictions = model.predict(X)

    # Check if predictions are binary (0 or 1)
    assert set(predictions).issubset({0, 1}), "Predictions should be binary."

def test_model_probability():
    # Load sample data
    data = pd.read_csv("data/Hypertension-risk-model-main.csv").dropna()
    X = data.drop("Risk", axis=1)

    # Initialize the model
    model = LogisticRegressionModel()

    # Train the model
    model.train(X, data["Risk"])

    # Get probability predictions
    probabilities = model.predict_proba(X)

    # Check if probabilities are between 0 and 1
    assert all(0 <= prob <= 1 for prob in probabilities), "Probabilities should be between 0 and 1."