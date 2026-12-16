import numpy as np
from scipy.signal import butter, filtfilt

# Preprocessing configuration
SAMPLING_RATE = 173.61
CUTOFF_FREQUENCY = 40.0
FILTER_ORDER = 4
WINDOW_SIZE = 512
INFERENCE_STRIDE = 512
BONN_SAMPLES = 4096


def filter_signal(signal, sampling_rate=SAMPLING_RATE):
    """Apply a zero-phase Butterworth low-pass filter."""

    b, a = butter(
        FILTER_ORDER,
        CUTOFF_FREQUENCY,
        btype="low",
        fs=sampling_rate
    )

    return filtfilt(b, a, signal)


def create_windows(
    signal,
    window_size=WINDOW_SIZE,
    stride=INFERENCE_STRIDE
):
    """Split an EEG signal into complete windows."""

    if len(signal) < window_size:
        raise ValueError("EEG signal is too short.")

    starts = np.arange(
        0,
        len(signal) - window_size + 1,
        stride
    )

    windows = signal[
        starts[:, None] + np.arange(window_size)
    ]

    return windows.astype(np.float32)


def normalize_windows(windows, mean, std):
    """Apply normalization parameters from training."""

    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError("Invalid normalization parameters.")

    std = max(float(std), 1e-8)

    return ((windows - mean) / std).astype(np.float32)


def prepare_signal(
    signal,
    sampling_rate=SAMPLING_RATE,
    is_bonn=False
):
    """Validate, filter and split an EEG signal."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError("Only single-channel EEG is supported.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Invalid EEG values.")

    if not np.isclose(
        sampling_rate,
        SAMPLING_RATE,
        rtol=0,
        atol=1e-6
    ):
        raise ValueError("Unsupported sampling frequency.")

    if is_bonn:
        if len(signal) < BONN_SAMPLES:
            raise ValueError("Incomplete Bonn EEG signal.")

        signal = signal[:BONN_SAMPLES]

    if len(signal) < WINDOW_SIZE:
        raise ValueError("EEG signal is too short.")

    filtered_signal = filter_signal(signal, sampling_rate)

    windows = create_windows(filtered_signal)

    return filtered_signal, windows


def preprocess_signal(
    signal,
    mean,
    std,
    sampling_rate=SAMPLING_RATE,
    is_bonn=False
):
    """Prepare an EEG signal for model inference."""

    filtered_signal, windows = prepare_signal(
        signal,
        sampling_rate,
        is_bonn
    )

    normalized_windows = normalize_windows(
        windows,
        mean,
        std
    )

    return normalized_windows[:, None, :]