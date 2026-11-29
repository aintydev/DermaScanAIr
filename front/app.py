import os
import logging
from pathlib import Path
from PIL import Image
import pandas as pd
import torch
import joblib
import requests
import streamlit as st

from utils.constants import (
    CLASSE_FR_PATIENT,
    CLASSE_MALIGNES,
    DIAG_MALIN,
)

# Récupérer la version de l'application
VERSION = os.getenv("APP_VERSION", "dev")


@st.cache_resource
def get_logger() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("dermascanair.front")


@st.cache_resource
def load_multipliers():
    # Chargement des coefficients optimisés et conversion en Tensor PyTorch
    multipliers_np = joblib.load("best_multipliers.joblib")
    multipliers = torch.from_numpy(
        multipliers_np
    ).float()  # Conversion en tenseur float32

    return multipliers


logger = get_logger()
multipliers = load_multipliers()

st.set_page_config(
    page_title="ISIC Skin Lesion Classifier", page_icon="🩺", layout="centered"
)

st.sidebar.info(f"Version : {VERSION}")

HEADER_IMAGE = "/app/assets/logo_dermascanair_2.jpeg"

if Path(HEADER_IMAGE).exists() or HEADER_IMAGE.startswith(("http://", "https://")):
    st.image(HEADER_IMAGE, use_container_width=True)
else:
    logger.warning("Logo introuvable à l'emplacement : %s", HEADER_IMAGE)
    st.write("🖼️")

st.title("Assistant IA - Diagnostic de Lésions Cutanées")
st.markdown(
    " Analyse de lésions cutanées par un modèle d'IA entrainé sur des données ISIC 2019 de Kaggle."
    " La prédiction donne un premier dignostic de la lésion, il est indispensable de le confirmer par"
    " un spécialiste en dermatologie."
)
st.markdown("---")

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
logger.info("Streamlit initialisé avec API_URL=%s", API_URL)

uploaded_file = st.file_uploader(
    "Téléchargez une image de grain de beauté ou de lésion (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)


def parse_api_error(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except ValueError:
        pass
    return response.text or "Réponse vide ou non-JSON"


try:
    config_response = requests.get(f"{API_URL}/config")
    if config_response.status_code == 200:
        api_config = config_response.json()

        # Récupération et stockage dans la session Streamlit
        st.session_state["model_binary_torch"] = api_config.get("model_binary_torch")
        st.session_state["model_multi_torch"] = api_config.get("model_multi_torch")
        st.session_state["model_multi_version"] = api_config.get("model_multi_version")

    else:
        st.error(
            f"Erreur de l'API ({config_response.status_code}) :"
            f" {parse_api_error(config_response)}"
        )
except Exception as e:
    logger.exception("API Hors-ligne : %s", e)
    st.sidebar.warning(f"⚠️ API Hors-ligne : {e}")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    file_payload = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type,
        )
    }

    tab1, tab2 = st.tabs(["Prédiction binaire", "Prédiction multiclasses"])

    # ── Onglet Classe binaire ──────────────────────────────────────────────────
    with tab1:
        st.subheader("Prédiction classe binaire")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Image soumise")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Résultats de l'analyse")

            st.info(f"ℹ️ Le modèle chargé est {st.session_state['model_binary_torch']}")

            if st.button(
                "Lancer l'analyse du modèle", type="primary", key="btn_binary"
            ):
                with st.spinner(
                    "Appel de l'API et traitement par le réseau de neurones..."
                ):
                    try:
                        response = requests.post(
                            f"{API_URL}/predict/binaire", files=file_payload, timeout=60
                        )

                        if response.status_code == 200:

                            result = response.json()
                            prediction = result["prediction"]
                            prob_malignant = result["probability_malignant"]
                            prob_benign = result["probability_benign"]

                            if prediction == "Malin":
                                st.error(f"🚨 Diagnostic : **{prediction}**")
                            else:
                                st.success(f"✅ Diagnostic : **{prediction}**")

                            st.metric(
                                label="Score de Malignité",
                                value=f"{prob_malignant * 100:.2f}%",
                            )
                            st.metric(
                                label="Score de Bénignité",
                                value=f"{prob_benign * 100:.2f}%",
                            )

                            st.warning(
                                "⚠️ *Avertissement médical : Cet outil est une aide à la"
                                " décision issue d'un projet de certification et ne se"
                                " substitue en aucun cas à un diagnostic dermatologique"
                                " professionnel.*"
                            )
                        else:
                            logger.error("API Hors-ligne : %s", {response.status_code})
                            st.error(
                                f"Erreur de l'API ({response.status_code}) :"
                                f" {parse_api_error(response)}"
                            )

                    except requests.exceptions.ConnectionError:
                        logger.error("Échec de connexion à l'API sur %s", API_URL)
                        st.error(
                            "❌ Impossible de joindre l'API FastAPI sur"
                            f" `{API_URL}/predict/binaire`. Vérifiez que le service est"
                            " démarré."
                        )
                    except Exception as e:
                        logger.exception("Erreur inattendue côté frontend Streamlit")
                        st.error(f"Une erreur technique est survenue : {e}")

    # ── Onglet Multi-Classes ───────────────────────────────────────────────────
    with tab2:
        st.subheader("Prédiction multiclasses")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Image soumise")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Résultats de l'analyse")
            st.info(
                f"ℹ️ Le modèle chargé est {st.session_state["model_multi_version"]}"
            )

            if st.button("Lancer l'analyse du modèle", type="primary", key="btn_multi"):
                with st.spinner(
                    "Appel de l'API et traitement par le réseau de neurones..."
                ):
                    try:
                        response = requests.post(
                            f"{API_URL}/predict/multi", files=file_payload, timeout=60
                        )

                        if response.status_code == 200:
                            result = response.json()
                            subtab1, subtab2 = st.tabs(
                                ["Prédictions brutes", "Prédictions ajustées"]
                            )

                            with subtab1:
                                st.write("Contenu des graphiques")

                                predicted_class = result["predicted_class"]
                                predicted_class_index = result["predicted_class_index"]
                                confidence = result["confidence"]
                                probabilities = result["probabilities"]

                                if predicted_class_index in CLASSE_MALIGNES:
                                    st.error(
                                        "🚨 Diagnostic :"
                                        f" {CLASSE_FR_PATIENT[predicted_class]} Prediction:"
                                        f" **{confidence * 100:.2f}%**"
                                    )
                                else:
                                    st.success(
                                        "✅ Diagnostic :"
                                        f" {CLASSE_FR_PATIENT[predicted_class]} Prediction:"
                                        f" **{confidence * 100:.2f}%**"
                                    )

                                data_list = [
                                    {
                                        "classe": CLASSE_FR_PATIENT[classe],
                                        "confiance": round(prob * 100, 2),
                                        "type": (
                                            "Malin" if classe in DIAG_MALIN else "Bénin"
                                        ),
                                    }
                                    for classe, prob in probabilities.items()
                                ]

                                df = (
                                    pd.DataFrame(data_list)
                                    .sort_values(by="confiance", ascending=False)
                                    .reset_index(drop=True)
                                )

                                st.dataframe(
                                    df,
                                    column_config={
                                        "classe": st.column_config.TextColumn("Classe"),
                                        "type": st.column_config.TextColumn("Type"),
                                        "confiance": st.column_config.ProgressColumn(
                                            "Confiance (%)",
                                            min_value=0,
                                            max_value=100,
                                            format="%.2f%%",
                                        ),
                                    },
                                    use_container_width=True,
                                )

                                st.warning(
                                    "⚠️ *Avertissement médical : Cet outil est une aide à la"
                                    " décision issue d'un projet de certification et ne se"
                                    " substitue en aucun cas à un diagnostic dermatologique"
                                    " professionnel.*"
                                )
                            with subtab2:
                                predicted_class_adj = result["predicted_class_adj"]
                                predicted_class_adj_index = result[
                                    "predicted_class_adj_index"
                                ]
                                confidence_adj = result["confidence_adj"]
                                probabilities_adj = result["probabilities_adj"]

                                if predicted_class_adj in CLASSE_MALIGNES:
                                    st.error(
                                        "🚨 Diagnostic :"
                                        f" {CLASSE_FR_PATIENT[predicted_class_adj]} Prediction:"
                                        f" **{confidence * 100:.2f}%**"
                                    )
                                else:
                                    st.success(
                                        "✅ Diagnostic :"
                                        f" {CLASSE_FR_PATIENT[predicted_class_adj]} Prediction:"
                                        f" **{confidence * 100:.2f}%**"
                                    )

                                data_adj_list = [
                                    {
                                        "classe": CLASSE_FR_PATIENT[classe],
                                        "confiance": round(prob * 100, 2),
                                        "type": (
                                            "Malin" if classe in DIAG_MALIN else "Bénin"
                                        ),
                                    }
                                    for classe, prob in probabilities_adj.items()
                                ]

                                df_adj = (
                                    pd.DataFrame(data_adj_list)
                                    .sort_values(by="confiance", ascending=False)
                                    .reset_index(drop=True)
                                )

                                st.dataframe(
                                    df_adj,
                                    column_config={
                                        "classe": st.column_config.TextColumn("Classe"),
                                        "type": st.column_config.TextColumn("Type"),
                                        "confiance": st.column_config.ProgressColumn(
                                            "Confiance (%)",
                                            min_value=0,
                                            max_value=100,
                                            format="%.2f%%",
                                        ),
                                    },
                                    use_container_width=True,
                                )

                                st.warning(
                                    "⚠️ *Avertissement médical : Cet outil est une aide à la"
                                    " décision issue d'un projet de certification et ne se"
                                    " substitue en aucun cas à un diagnostic dermatologique"
                                    " professionnel.*"
                                )

                        else:
                            logger.error("API Hors-ligne : %s", {response.status_code})
                            st.error(
                                f"Erreur de l'API ({response.status_code}) :"
                                f" {parse_api_error(response)}"
                            )
                    except requests.exceptions.ConnectionError:
                        logger.error("Échec de connexion à l'API sur %s", API_URL)
                        st.error(
                            "❌ Impossible de joindre l'API FastAPI sur"
                            f" `{API_URL}/predict/multi`. Vérifiez que le service est"
                            " démarré."
                        )
                    except Exception as e:
                        logger.exception("Erreur inattendue côté frontend Streamlit")
                        st.error(f"Une erreur technique est survenue : {e}")
