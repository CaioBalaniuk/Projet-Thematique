import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.data_loader import load_default_dataset
from src.prediction import load_model, predict


def evaluate_model(model_name):

    _, checkpoint = load_model(model_name)

    test_files = set(checkpoint["test_files"])
    classes = checkpoint["classes"]

    dataset = load_default_dataset()

    test_dataset = [
        item for item in dataset
        if item["filename"] in test_files
    ]

    if not test_dataset:
        raise ValueError("No test signals found.")

    if len(test_dataset) != len(test_files):
        raise ValueError("Incomplete test dataset.")

    y_true = []
    y_pred = []

    for item in test_dataset:

        result = predict(
            item["signal"],
            model_name=model_name,
            is_bonn=True
        )

        y_true.append(item["label"])
        y_pred.append(result["predicted_class"])

    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred,
            labels=classes
        ),
        "classes": classes,
        "n_signals": len(y_true)
    }