# Graphical Interface — EEG & AI

## 1. Overview

This graphical interface, developed in Python with Streamlit, allows users to visualize and classify EEG signals using machine learning models trained on the Bonn EEG dataset.

The application supports both the original Bonn dataset and external EEG data imported by the user, provided that the uploaded signals follow the required input format and are compatible with the preprocessing and training conditions.

Users can compare model predictions, evaluate model performance, visualize classification probabilities and export results without rerunning the training notebooks or interacting directly with Python code.

## 2. Installation

### 2.1. Requirements

- Python 3.12 (recommended)
- pip
- Git (optional if downloading the repository manually)
- A web browser

Conda is not required. The application can run in any compatible Python environment, including Conda, a Python virtual environment (venv), or a local Python installation.

### 2.2. Download the project

```bash
git clone https://github.com/CaioBalaniuk/Projet-Thematique.git
cd Projet-Thematique
```

Alternatively, download the repository as a ZIP file from GitHub, extract it and open a terminal in the extracted folder.

### 2.3. Set up the Python environment

Choose one of the following options.

#### Option A — Using Conda

```bash
conda create -n eeg-app python=3.12 -y
conda activate eeg-app
```

#### Option B — Using Python virtual environments (venv)

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

#### Option C — Using a local Python installation

If Python is already installed, no dedicated environment is required. Check your installation:

```bash
python --version
python -m pip --version
```

A virtual environment is recommended to avoid dependency conflicts. On some systems, use `python3` instead of `python` consistently.

### 2.4. Install dependencies

Regardless of the selected environment, install all required
Python libraries using the provided `requirements.txt` file:

```bash
python -m pip install -r requirements.txt
```

| Library | Purpose |
| --- | --- |
| Streamlit | Graphical user interface |
| NumPy | Numerical operations |
| Pandas | Data organization and CSV export |
| SciPy | EEG filtering and preprocessing |
| Scikit-learn | LDA classification and evaluation metrics |
| PyTorch | Neural network loading and inference |
| Plotly | Interactive charts and signal visualization |
| Joblib | Loading trained scikit-learn models |

No separate web server or database installation is required.

## 3. Project Structure

```text
Projet-Thematique/
├── app.py
├── README.md
├── README_INTERFACE.md
├── models/
│   ├── transformer.pth
│   ├── lstm.pth
│   ├── cnn.pth
│   └── lda.joblib
├── data/
│   └── raw/
│       ├── A (Z)/
│       ├── B (O)/
│       ├── C (N)/
│       ├── D (F)/
│       └── E (S)/
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── preprocessing.py
    ├── models.py
    ├── prediction.py
    └── evaluation.py
```

This is the intended project structure. Model files that have not yet been delivered may be missing.

- `app.py`: Streamlit user interface.
- `data_loader.py`: EEG signal loading.
- `preprocessing.py`: filtering, windowing and normalization.
- `models.py`: neural network architectures.
- `prediction.py`: model loading and classification.
- `evaluation.py`: performance metrics and test set verification.

To use the Bonn dataset, place the original TXT files in the five `data/raw/` subdirectories shown above (100 signals per class). Obtain the raw data separately if it is not included in the repository. Uploading new signals does not require the local dataset, whereas global evaluation on Bonn does.

## 4. Running the Application

Open a terminal in the project root. If you created a dedicated Python environment, activate it first.

For Conda:

```bash
conda activate eeg-app
```

For venv on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

For venv on Linux/macOS:

```bash
source .venv/bin/activate
```

If you installed dependencies directly in your local Python installation, no activation is required.

Start the application:

```bash
python -m streamlit run app.py
```

The interface normally opens automatically in your browser at http://localhost:8501. If it does not, open this address manually.

The application runs locally and can be used without an internet connection once the dependencies, trained model files and any required local data are available. The local Bonn dataset is not required when analyzing uploaded signals.

To stop the application, press `Ctrl+C` in the terminal.

## 5. Using the Interface

The interface is currently displayed in French. The original page and button names are included below for reference.

### Home (Accueil)

Overview of the project and its models.

### EEG Analysis (Analyse EEG)

1. Select a signal from the Bonn dataset or upload a TXT file.
2. Visualize the original signal and, if needed, its filtered version.
3. Select an available model.
4. Click **Lancer l'analyse** (Run analysis).
5. Review the predicted class, estimated probabilities and number of analyzed windows.
6. Download the results as a CSV file.

#### Importing External EEG Data

The application is not limited to the original Bonn EEG dataset. Users can import their own EEG recordings without modifying the source code or retraining the models, provided the recordings are compatible with the current pipeline.

Uploaded signals must meet the following requirements:

- File format: `.txt`.
- Single-channel EEG recording.
- One numerical sample per line.
- No headers or non-numerical information.
- No missing or infinite values.
- Sampling frequency: 173.61 Hz.
- Minimum signal length: 512 samples.
- Signal units and acquisition conditions compatible with the training data.

Multiple TXT files can be uploaded on the EEG Analysis page, allowing users to select and analyze each recording individually. External signals do not need to contain class labels.

The application automatically applies filtering, windowing, normalization and classification using the selected trained model.

Automatic resampling and multichannel EEG processing are not currently supported. Format compatibility alone does not guarantee reliable classification on external datasets; generalization must be evaluated before clinical use.

### Model Comparison (Comparaison des modèles)

Select a signal and run the comparison to obtain predictions and probabilities from the available models. Results can be exported as a CSV file.

The **Évaluation globale des modèles** (Global model evaluation) section calculates accuracy, macro-averaged precision, recall and F1-score, as well as confusion matrices, using the test signals listed in each model's metadata. The interface checks whether the test file lists are identical. A direct comparison requires a common test protocol independent of training.

### About (À propos)

General information about the project and the application's limitations.

## 6. Classification Pipeline

```text
EEG signal
    ↓
Low-pass filtering
    ↓
Windowing
    ↓
Normalization
    ↓
Trained model
    ↓
Window-level probabilities
    ↓
Average probabilities
    ↓
Signal-level predicted class
```

The currently supported preprocessing pipeline uses a fourth-order Butterworth low-pass filter with a cutoff frequency of 40 Hz, applied using `filtfilt`, followed by windows of 512 samples and an inference stride of 512 samples. Global normalization uses parameters calculated from the training data and stored with each model. For Bonn signals, the first 4096 samples are used, resulting in eight windows. For newly uploaded signals, only complete windows are analyzed.

## 7. Models and Integration

| Model | Expected file | Current status |
| --- | --- | --- |
| Transformer | `transformer.pth` | Integrated and tested |
| LSTM | `lstm.pth` | Integration prepared; final validation pending |
| CNN | `cnn.pth` | Architecture and compatibility to be confirmed |
| LDA | `lda.joblib` | Integration prepared; final validation pending |

PyTorch checkpoint files must contain the keys `model_state_dict`, `model_config`, `preprocessing`, `classes` and `test_files`. The `preprocessing` dictionary contains `mean`, `std`, `sampling_rate`, `window_size`, `stride` and `normalization`. Test files must be identified by their unique original filenames.

The LDA file must contain the trained classifier under the `model` key, along with `preprocessing`, `classes` and `test_files`. The current loader assumes classification based on the 512 normalized values of each window; any additional transformation must be reproduced during inference. Only load joblib files from trusted sources.

Each PyTorch model must also have its exact architecture implemented in `src/models.py` and registered in `MODEL_CLASSES` in `src/prediction.py`. Therefore, the CNN will not become available simply by adding its weights file until its architecture has been integrated.

After integration, place the trained model files in `models/`. Available models are detected automatically. The model-loading cache accounts for file modification timestamps. Replacing compatible weights does not require changes to the interface.

## 8. Verification

From the project root, using the Python installation or environment configured above:

```bash
python -c "from src.prediction import get_available_models; print(get_available_models())"
python -c "from src.evaluation import evaluate_model; print(evaluate_model('Transformer'))"
python -c "from src.evaluation import check_test_sets; from src.prediction import get_available_models; print(check_test_sets(get_available_models()))"
```

The second command requires the Transformer checkpoint and the local test data. After receiving a new model, verify that its predictions and performance metrics reproduce those of the corresponding notebook. The presence of a model file does not guarantee compatibility.

## 9. Limitations

This application is an academic research prototype. The predicted classes and estimated probabilities correspond to the classification task studied using the Bonn dataset. They do not constitute a medical diagnosis or a clinically validated estimate. Generalization to other devices, populations and acquisition conditions must be evaluated before any clinical use. Avoid uploading identifiable patient data in an unauthorized environment.
