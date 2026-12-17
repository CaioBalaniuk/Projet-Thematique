from pathlib import Path
from functools import lru_cache
import torch
import numpy as np

from src.models import TransformerEEG, LSTMEEG
import joblib
from src.preprocessing import preprocess_signal


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


# Model registry
MODEL_FILES = {
    "Transformer": "transformer.pth",
    "LSTM": "lstm.pth",
    "CNN": "cnn.pth",
    "LDA": "lda.joblib"
}


MODEL_CLASSES = {
    "Transformer": TransformerEEG,
    "LSTM": LSTMEEG
}


def is_model_available(model_name):

    if model_name not in MODEL_FILES:
        return False

    model_path = MODELS_DIR / MODEL_FILES[model_name]

    if model_name == "LDA":
        return model_path.is_file()

    return (
        model_name in MODEL_CLASSES
        and model_path.is_file()
    )


def load_model(model_name):

    if model_name not in MODEL_FILES:
        raise ValueError(f"Unknown model: {model_name}")

    model_path = MODELS_DIR / MODEL_FILES[model_name]

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path.name}"
        )

    if model_name != "LDA" and model_name not in MODEL_CLASSES:
        raise NotImplementedError(
            f"Model not integrated: {model_name}"
        )

    # Detect changes in the model file
    file_version = model_path.stat().st_mtime_ns

    return load_cached_model(model_name, file_version)


@lru_cache(maxsize=4)
def load_cached_model(model_name, file_version):

    model_path = MODELS_DIR / MODEL_FILES[model_name]

    # Load scikit-learn models
    if model_name == "LDA":

        checkpoint = joblib.load(model_path)

        model = checkpoint["model"]

        return model, checkpoint

    # Load PyTorch models
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model_class = MODEL_CLASSES[model_name]

    model = model_class(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


def predict(
    signal,
    model_name="Transformer",
    sampling_rate=173.61,
    is_bonn=False
):

    model, checkpoint = load_model(model_name)

    params = checkpoint["preprocessing"]
    classes = list(checkpoint["classes"])

    # Check preprocessing compatibility
    expected = {
        "window_size": 512,
        "stride": 512,
        "normalization": "global"
    }

    for key, value in expected.items():

        if params[key] != value:
            raise ValueError(
                f"Incompatible preprocessing: {key}"
            )

    if not np.isclose(
        sampling_rate,
        params["sampling_rate"],
        rtol=0,
        atol=1e-6
    ):
        raise ValueError(
            "Incompatible sampling frequency."
        )

    # Prepare normalized EEG windows
    windows = preprocess_signal(
        signal,
        mean=params["mean"],
        std=params["std"],
        sampling_rate=sampling_rate,
        is_bonn=is_bonn
    )

    # LDA inference
    if model_name == "LDA":

        features = windows.reshape(len(windows), -1)

        window_probabilities = model.predict_proba(features)

        # Match classifier output to checkpoint class order
        lda_classes = [
            classes[int(c)]
            if isinstance(c, (int, np.integer))
            else str(c)
            for c in model.classes_
        ]

        if set(lda_classes) != set(classes):
            raise ValueError("Incompatible LDA classes.")

        indices = [
            lda_classes.index(label)
            for label in classes
        ]

        window_probabilities = window_probabilities[:, indices]

    # PyTorch inference
    else:

        inputs = torch.from_numpy(windows).float()

        with torch.inference_mode():

            logits = model(inputs)

            window_probabilities = torch.softmax(
                logits,
                dim=1
            ).cpu().numpy()

    # Aggregate window probabilities
    probabilities = window_probabilities.mean(axis=0)

    predicted_index = int(np.argmax(probabilities))

    return {
        "model": model_name,

        "predicted_class": classes[predicted_index],

        "confidence": float(
            probabilities[predicted_index]
        ),

        "probabilities": {
            label: float(probability)
            for label, probability
            in zip(classes, probabilities)
        },

        "window_probabilities": window_probabilities,

        "n_windows": len(windows)
    }

# Backward compatibility
def load_transformer():
    return load_model("Transformer")


def predict_transformer(
    signal,
    sampling_rate=173.61,
    is_bonn=False
):
    return predict(
        signal,
        model_name="Transformer",
        sampling_rate=sampling_rate,
        is_bonn=is_bonn
    )


def get_available_models():
    return [
        name for name in MODEL_FILES
        if is_model_available(name)
    ]


def compare_models(
    signal,
    sampling_rate=173.61,
    is_bonn=False
):
    results = {}
    errors = {}

    for model_name in get_available_models():

        try:
            results[model_name] = predict(
                signal,
                model_name=model_name,
                sampling_rate=sampling_rate,
                is_bonn=is_bonn
            )

        except Exception as error:
            errors[model_name] = str(error)

    return results, errors