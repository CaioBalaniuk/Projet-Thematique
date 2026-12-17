from pathlib import Path
import numpy as np

# Dataset configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

CLASSES = {
    "A": "A (Z)",
    "B": "B (O)",
    "C": "C (N)",
    "D": "D (F)",
    "E": "E (S)"
}

# Clinical descriptions of Bonn EEG classes
CLASS_DESCRIPTIONS = {
    "A": "Sujet sain — yeux ouverts",
    "B": "Sujet sain — yeux fermés",
    "C": "Activité interictale — région opposée au foyer épileptique",
    "D": "Activité interictale — région du foyer épileptique",
    "E": "Activité ictale — crise épileptique"
}

SAMPLING_RATE = 173.61


def load_signal(file):
    """Load a single EEG signal from a TXT file."""

    signal = np.loadtxt(file)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Invalid EEG signal shape.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Invalid values in EEG signal.")

    return signal


def get_available_files(label):
    """Return all available files for a given class."""

    folder = DATA_DIR / CLASSES[label]

    return sorted(folder.glob("*.txt"))


def load_default_dataset():
    """Load all signals from the Bonn EEG dataset."""

    dataset = []

    for label in CLASSES:
        for file in get_available_files(label):
            dataset.append({
                "filename": file.name,
                "label": label,
                "signal": load_signal(file)
            })

    return dataset


def load_uploaded_file(file):
    """Load an EEG signal uploaded by the user."""

    return {
        "filename": file.name,
        "label": None,
        "signal": load_signal(file)
    }