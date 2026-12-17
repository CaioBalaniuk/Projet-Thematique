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

def check_test_sets(model_names):

    test_sets = {}

    for model_name in model_names:

        _, checkpoint = load_model(model_name)

        test_files = checkpoint["test_files"]

        if len(test_files) != len(set(test_files)):
            raise ValueError(
                f"Duplicate test files in {model_name}."
            )

        if not test_files:
            raise ValueError(
                f"Empty test set in {model_name}."
            )

        test_sets[model_name] = set(test_files)

    if not test_sets:
        raise ValueError("No models available.")

    reference_model = next(iter(test_sets))
    reference_set = test_sets[reference_model]

    identical = all(
        files == reference_set
        for files in test_sets.values()
    )

    common_files = set.intersection(*test_sets.values())

    return {
        "identical": identical,
        "reference_model": reference_model,
        "n_models": len(test_sets),
        "n_common_files": len(common_files),
        "test_sizes": {
            name: len(files)
            for name, files in test_sets.items()
        }
    }