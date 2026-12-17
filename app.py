import hashlib
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd
from src.evaluation import evaluate_model, check_test_sets
from src.prediction import (
    predict,
    is_model_available,
    get_available_models,
    compare_models,
    MODELS_DIR,
    MODEL_FILES
)
from src.data_loader import (
    CLASSES,
    CLASS_DESCRIPTIONS,
    SAMPLING_RATE,
    get_available_files,
    load_signal,
    load_uploaded_file
)
from src.preprocessing import prepare_signal



# Page configuration
st.set_page_config(
    page_title="EEG & IA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "analysis_context" not in st.session_state:
    st.session_state.analysis_context = None

if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = None

if "comparison_context" not in st.session_state:
    st.session_state.comparison_context = None

if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = None

if "evaluation_context" not in st.session_state:
    st.session_state.evaluation_context = None


def model_version(model_name):
    path = MODELS_DIR / MODEL_FILES[model_name]
    try:
        info = path.stat()
        return (model_name, info.st_mtime_ns, info.st_size)
    except FileNotFoundError:
        return (model_name, None, None)


def signal_context(signal, filename, label, sampling_rate, models):
    digest = hashlib.sha256(np.ascontiguousarray(signal).tobytes()).hexdigest()
    return (filename, label, float(sampling_rate), digest, signal.shape,
            str(signal.dtype), tuple(model_version(name) for name in models))


def plot_signal(signal, sampling_rate, title="Signal EEG"):

    time = np.arange(len(signal)) / sampling_rate

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time,
            y=signal,
            mode="lines",
            name="EEG",
            line=dict(color="#2563EB", width=1)
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Temps (s)",
        yaxis_title="Amplitude",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    return fig

# Sidebar
st.sidebar.title("EEG & IA")

page = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Analyse EEG",
        "Comparaison des modèles",
        "À propos"
    ]
)

# Home page
if page == "Accueil":

    st.title("Analyse des signaux EEG par intelligence artificielle")

    st.markdown(
        "Projet thématique — Centrale Méditerranée"
    )

    st.divider()

    st.write(
        "Cette application permet d'analyser des signaux EEG "
        "à l'aide de modèles d'intelligence artificielle."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Modèles", "4")
    col2.metric("Classes", "5")
    col3.metric("Signaux Bonn", "500")

    st.subheader("Modèles disponibles")

    st.markdown("""
    - LSTM
    - Transformer
    - Analyse discriminante linéaire (LDA)
    """)

# EEG analysis page
elif page == "Analyse EEG":

    st.title("Analyse EEG")

    source = st.radio(
        "Source des données",
        [
            "Base de données Bonn EEG",
            "Importer de nouvelles données"
        ]
    )

    signal = None
    filename = None
    label = None
    sampling_rate = SAMPLING_RATE

    # Default dataset
    if source == "Base de données Bonn EEG":

        col1, col2 = st.columns(2)

        with col1:
            label = st.selectbox(
                "Sélectionner une classe",
                list(CLASSES.keys())
            )

        available_files = get_available_files(label)

        if available_files:

            with col2:
                selected_file = st.selectbox(
                    "Sélectionner un signal",
                    available_files,
                    format_func=lambda file: file.name
                )

            signal = load_signal(selected_file)
            filename = selected_file.name

        else:
            st.warning("Aucun fichier disponible.")

    # Uploaded dataset
    else:

        files = st.file_uploader(
            "Importer les signaux EEG",
            type=["txt"],
            accept_multiple_files=True
        )

        sampling_rate = st.number_input(
            "Fréquence d'échantillonnage (Hz)",
            min_value=1.0,
            value=173.61
        )

        if files:

            selected_file = st.selectbox(
                "Sélectionner un signal",
                files,
                format_func=lambda file: file.name
            )

            try:
                selected_file.seek(0)
                data = load_uploaded_file(selected_file)

                signal = data["signal"]
                filename = data["filename"]

            except ValueError:
                st.error("Format de signal EEG invalide.")

    # Signal visualization
    if signal is not None:

        st.divider()

        st.subheader("Informations du signal")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Fichier", filename)
        col2.metric("Échantillons", len(signal))
        col3.metric("Fréquence", f"{sampling_rate:.2f} Hz")
        col4.metric(
            "Durée",
            f"{len(signal) / sampling_rate:.2f} s"
        )

        if label is not None:
            st.write(f"Classe réelle : {label}")

        st.plotly_chart(
            plot_signal(signal, sampling_rate),
            use_container_width=True
        )

        # Preprocessing visualization
        if st.checkbox("Afficher le signal filtré"):

            try:
                filtered_signal, windows = prepare_signal(
                    signal,
                    sampling_rate,
                    is_bonn=(label is not None)
                )

                st.plotly_chart(
                    plot_signal(
                        filtered_signal,
                        sampling_rate,
                        title="Signal EEG filtré — 40 Hz"
                    ),
                    use_container_width=True
                )

                col1, col2, col3 = st.columns(3)

                col1.metric("Fenêtres", len(windows))
                col2.metric("Taille des fenêtres", 512)
                col3.metric("Fréquence de coupure", "40 Hz")

            except ValueError as error:
                st.error(str(error))

        st.divider()

        st.subheader("Classification du signal")

        model = st.selectbox(
            "Sélectionner un modèle",
            ["Transformer", "LSTM", "CNN", "LDA"]
        )

        available = is_model_available(model)

        if not available:
            st.info(
                f"Le modèle {model} n'est pas encore disponible."
            )

        context = signal_context(signal, filename, label, sampling_rate, [model])
        if st.session_state.analysis_context != context or not available:
            st.session_state.analysis_result = None
            st.session_state.analysis_context = context

        if st.button(
            "Lancer l'analyse",
            type="primary",
            disabled=not available
        ):
            st.session_state.analysis_result = None
            try:
                with st.spinner("Analyse du signal EEG..."):

                    result = predict(
                        signal,
                        model_name=model,
                        sampling_rate=sampling_rate,
                        is_bonn=(label is not None)
                    )

                st.session_state.analysis_result = result
            except Exception as error:
                st.error(f"Erreur : {error}")

        if st.session_state.analysis_result is not None:
            result = st.session_state.analysis_result

            st.subheader("Résultats de la classification")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Classe prédite",
                result["predicted_class"]
            )

            col1.caption(
                CLASS_DESCRIPTIONS[result["predicted_class"]]
            )

            col2.metric(
                "Probabilité estimée",
                f"{result['confidence']:.2%}"
            )

            col3.metric(
                "Fenêtres analysées",
                result["n_windows"]
            )

            if label is not None:

                if result["predicted_class"] == label:
                    st.success(
                        "La prédiction correspond à la classe réelle."
                    )
                else:
                    st.warning(f"Classe réelle : {label}")

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=list(result["probabilities"].keys()),
                    y=list(result["probabilities"].values()),
                    marker_color="#2563EB"
                )
            )

            fig.update_layout(
                title="Probabilités par classe",
                xaxis_title="Classe",
                yaxis_title="Probabilité",
                yaxis=dict(
                    tickformat=".0%",
                    range=[0, 1]
                ),
                height=350
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Export classification results
            export_data = {
                "Fichier": filename,
                "Modèle": model,
                "Classe réelle": label,
                "Classe prédite": result["predicted_class"],
                "Probabilité estimée": result["confidence"],
                "Fenêtres analysées": result["n_windows"],
                "Fréquence (Hz)": sampling_rate
            }

            for class_name, probability in result["probabilities"].items():
                export_data[f"Probabilité {class_name}"] = probability

            df_export = pd.DataFrame([export_data])

            st.download_button(
                label="Télécharger les résultats (CSV)",
                data=df_export.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name=f"analyse_{model}_{filename}.csv",
                mime="text/csv"
            )

            st.caption(
                "Résultat expérimental. "
                "Ne constitue pas un diagnostic médical."
            )

    else:
        st.session_state.analysis_result = None
        st.session_state.analysis_context = None


# Model comparison page
elif page == "Comparaison des modèles":

    st.title("Comparaison des modèles")

    st.write(
        "Comparez les prédictions des différents modèles "
        "sur un même signal EEG."
    )

    available_models = get_available_models()

    st.subheader("Disponibilité des modèles")

    columns = st.columns(4)

    for col, model_name in zip(
        columns,
        ["Transformer", "LSTM", "CNN", "LDA"]
    ):
        with col:
            if model_name in available_models:
                st.success(f"{model_name} : Disponible")
            else:
                st.info(f"{model_name} : Indisponible")

    st.divider()

    # Data source selection
    source = st.radio(
        "Source des données",
        [
            "Base de données Bonn EEG",
            "Importer de nouvelles données"
        ]
    )

    signal = None
    filename = None
    label = None
    sampling_rate = SAMPLING_RATE

    if source == "Base de données Bonn EEG":

        col1, col2 = st.columns(2)

        with col1:
            label = st.selectbox(
                "Sélectionner une classe",
                list(CLASSES.keys())
            )

        available_files = get_available_files(label)

        if available_files:

            with col2:
                selected_file = st.selectbox(
                    "Sélectionner un signal",
                    available_files,
                    format_func=lambda file: file.name
                )

            signal = load_signal(selected_file)
            filename = selected_file.name

        else:
            st.warning("Aucun fichier disponible.")

    else:

        uploaded_file = st.file_uploader(
            "Importer un signal EEG",
            type=["txt"]
        )

        sampling_rate = st.number_input(
            "Fréquence d'échantillonnage (Hz)",
            min_value=1.0,
            value=173.61
        )

        if uploaded_file is not None:

            try:
                uploaded_file.seek(0)
                data = load_uploaded_file(uploaded_file)

                signal = data["signal"]
                filename = data["filename"]

            except ValueError:
                st.error("Format de signal EEG invalide.")

    if signal is not None:

        st.subheader("Signal EEG sélectionné")

        st.write(f"Fichier : {filename}")

        if label is not None:
            st.write(f"Classe réelle : {label}")

        st.plotly_chart(
            plot_signal(signal, sampling_rate),
            use_container_width=True
        )

        st.divider()

        context = signal_context(signal, filename, label, sampling_rate, available_models)
        if st.session_state.comparison_context != context:
            st.session_state.comparison_results = None
            st.session_state.comparison_context = context

        if st.button(
            "Comparer les modèles",
            type="primary",
            disabled=not available_models
        ):

            with st.spinner("Comparaison des modèles..."):

                results, errors = compare_models(
                    signal,
                    sampling_rate=sampling_rate,
                    is_bonn=(label is not None)
                )

            st.session_state.comparison_results = (results, errors)

        if st.session_state.comparison_results is not None:
            results, errors = st.session_state.comparison_results

            for model_name, error in errors.items():
                st.error(f"{model_name} : {error}")

            if results:

                st.subheader("Résultats de la comparaison")

                # Comparison table
                comparison = []

                for model_name, result in results.items():

                    row = {
                        "Modèle": model_name,
                        "Classe prédite": result["predicted_class"],
                        "Probabilité estimée": (
                            f"{result['confidence']:.2%}"
                        ),
                        "Fenêtres analysées": result["n_windows"]
                    }

                    if label is not None:
                        row["Prédiction correcte"] = (
                            "Oui"
                            if result["predicted_class"] == label
                            else "Non"
                        )

                    comparison.append(row)

                st.dataframe(
                    comparison,
                    use_container_width=True,
                    hide_index=True
                )

                df_comparison = pd.DataFrame(comparison)

                st.download_button(
                    label="Télécharger la comparaison (CSV)",
                    data=df_comparison.to_csv(index=False, sep=";").encode("utf-8-sig"),
                    file_name=f"comparaison_{filename}.csv",
                    mime="text/csv"
                )

                # Probability comparison chart
                fig = go.Figure()

                for model_name, result in results.items():

                    fig.add_trace(
                        go.Bar(
                            name=model_name,
                            x=list(result["probabilities"].keys()),
                            y=list(result["probabilities"].values())
                        )
                    )

                fig.update_layout(
                    title="Comparaison des probabilités par classe",
                    xaxis_title="Classe",
                    yaxis_title="Probabilité",
                    barmode="group",
                    yaxis=dict(
                        tickformat=".0%",
                        range=[0, 1]
                    ),
                    height=450
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Résultats expérimentaux. "
                    "Ne constituent pas un diagnostic médical."
                )

    else:
        st.session_state.comparison_results = None
        st.session_state.comparison_context = None

    st.divider()

    st.header("Évaluation globale des modèles")

    st.write(
        "Évaluez les performances des modèles "
        "sur leurs ensembles de test."
    )

        # Check test set compatibility
    if available_models:

        try:
            test_info = check_test_sets(available_models)

            if test_info["n_models"] == 1:

                st.info(
                    f"Un seul modèle disponible pour l'évaluation "
                    f"({test_info['n_common_files']} signaux de test)."
                )

            elif test_info["identical"]:

                st.success(
                    f"Tous les modèles utilisent le même ensemble "
                    f"de {test_info['n_common_files']} signaux de test."
                )

            else:

                st.warning(
                    "Les modèles utilisent des ensembles de test "
                    "différents. La comparaison directe des "
                    "performances doit être interprétée avec prudence."
                )

                st.write(
                    f"Signaux de test communs : "
                    f"{test_info['n_common_files']}"
                )

                st.dataframe(
                    [
                        {
                            "Modèle": name,
                            "Signaux de test": size
                        }
                        for name, size in test_info["test_sizes"].items()
                    ],
                    hide_index=True,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                f"Impossible de vérifier les ensembles de test : {error}"
            )

    st.caption(
        "Une comparaison directe nécessite "
        "un ensemble de test identique pour tous les modèles."
    )

    evaluation_context = tuple(model_version(name) for name in available_models)
    if st.session_state.evaluation_context != evaluation_context:
        st.session_state.evaluation_results = None
        st.session_state.evaluation_context = evaluation_context

    if st.button(
        "Évaluer les modèles",
        type="primary",
        disabled=not available_models
    ):

        evaluations = []
        evaluation_errors = {}

        progress = st.progress(0)

        for index, model_name in enumerate(available_models):

            try:

                with st.spinner(
                    f"Évaluation du modèle {model_name}..."
                ):

                    result = evaluate_model(model_name)

                    evaluations.append(result)

            except Exception as error:

                evaluation_errors[model_name] = str(error)

            progress.progress(
                (index + 1) / len(available_models)
            )

        st.session_state.evaluation_results = (evaluations, evaluation_errors)

    if st.session_state.evaluation_results is not None:
        evaluations, evaluation_errors = st.session_state.evaluation_results
        for model_name, error in evaluation_errors.items():
            st.error(f"{model_name} : {error}")

        if evaluations:

            st.subheader("Performances globales")

            # Metrics table
            metrics_table = []

            for result in evaluations:

                metrics_table.append({
                    "Modèle": result["model"],
                    "Exactitude": f"{result['accuracy']:.2%}",
                    "Précision": f"{result['precision']:.2%}",
                    "Rappel": f"{result['recall']:.2%}",
                    "F1-score": f"{result['f1']:.2%}",
                    "Signaux de test": result["n_signals"]
                })

            st.dataframe(
                metrics_table,
                use_container_width=True,
                hide_index=True
            )

            df_metrics = pd.DataFrame(metrics_table)

            st.download_button(
                label="Télécharger les performances (CSV)",
                data=df_metrics.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name="performances_modeles.csv",
                mime="text/csv"
            )

            # Metrics comparison chart
            fig = go.Figure()

            for result in evaluations:

                fig.add_trace(
                    go.Bar(
                        name=result["model"],
                        x=[
                            "Exactitude",
                            "Précision",
                            "Rappel",
                            "F1-score"
                        ],
                        y=[
                            result["accuracy"],
                            result["precision"],
                            result["recall"],
                            result["f1"]
                        ]
                    )
                )

            fig.update_layout(
                title="Comparaison des performances",
                barmode="group",
                yaxis=dict(
                    tickformat=".0%",
                    range=[0, 1]
                ),
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Confusion matrices
            st.subheader("Matrices de confusion")

            for result in evaluations:

                st.markdown(f"**{result['model']}**")

                fig = go.Figure(
                    data=go.Heatmap(
                        z=result["confusion_matrix"],
                        x=result["classes"],
                        y=result["classes"],
                        colorscale="Blues",
                        text=result["confusion_matrix"],
                        texttemplate="%{text}"
                    )
                )

                fig.update_layout(
                    xaxis_title="Classe prédite",
                    yaxis_title="Classe réelle",
                    height=400
                )

                fig.update_yaxes(
                    autorange="reversed"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.caption(
                "La précision, le rappel et le F1-score "
                "sont calculés avec une moyenne macro."
            )

# About page
elif page == "À propos":

    st.title("À propos du projet")

    st.write(
        "Projet thématique EEG et Intelligence Artificielle "
        "— Centrale Méditerranée."
    )

    st.warning(
        "Cette application est un prototype de recherche "
        "et ne constitue pas un outil de diagnostic médical."
    )