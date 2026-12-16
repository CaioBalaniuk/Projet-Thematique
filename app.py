import streamlit as st
import numpy as np
import plotly.graph_objects as go

from src.data_loader import (
    CLASSES,
    SAMPLING_RATE,
    get_available_files,
    load_signal,
    load_uploaded_file
)

# Page configuration
st.set_page_config(
    page_title="EEG & IA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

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

    col1.metric("Modèles", "3")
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

        st.divider()

        st.subheader("Classification du signal")

        model = st.selectbox(
            "Sélectionner un modèle",
            ["Transformer", "LSTM", "LDA"]
        )

        if st.button("Lancer l'analyse"):
            st.info(
                "Module de prédiction en cours de développement."
            )
# Model comparison page
elif page == "Comparaison des modèles":

    st.title("Comparaison des modèles")

    st.info("Cette fonctionnalité sera disponible prochainement.")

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