from pathlib import Path
import torch
import numpy as np

from src.preprocessing import preprocess_signal
from src.models import TransformerEEG


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def load_transformer():
    """Load the trained Transformer on CPU."""

    checkpoint = torch.load(
        MODELS_DIR / "transformer.pth",
        map_location="cpu",
        weights_only=True
    )

    model = TransformerEEG(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


def predict_transformer(
    signal,
    sampling_rate=173.61,
    is_bonn=False
):
    """Classify an EEG signal using the trained Transformer."""

    model, checkpoint = load_transformer()

    params = checkpoint["preprocessing"]
    classes = checkpoint["classes"]

    # Preprocess the EEG signal
    windows = preprocess_signal(
        signal,
        mean=params["mean"],
        std=params["std"],
        sampling_rate=sampling_rate,
        is_bonn=is_bonn
    )

    # Convert NumPy array to PyTorch tensor
    inputs = torch.from_numpy(windows).float()

    # Model inference
    with torch.inference_mode():

        logits = model(inputs)

        window_probabilities = torch.softmax(
            logits,
            dim=1
        ).cpu().numpy()

    # Aggregate window predictions
    probabilities = window_probabilities.mean(axis=0)

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": classes[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            label: float(probability)
            for label, probability in zip(
                classes,
                probabilities
            )
        },
        "window_probabilities": window_probabilities,
        "n_windows": len(windows)
    }