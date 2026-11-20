from pathlib import Path
import requests
import streamlit as st
import pandas as pd
from PIL import Image

from src.dermascanair.constants import (
    CLASSE_MALIGNES,
    CLASSE_FR_PATIENT,
    DIAG_COLS,
    DIAG_MALIN,
)

# Configuration de la page Streamlit
st.set_page_config(
    page_title="ISIC Skin Lesion Classifier", page_icon="🩺", layout="centered"
)

# Chemin du logo
HEADER_IMAGE = "/app/assets/logo_dermascanair.jpeg"

if Path(HEADER_IMAGE).exists() or HEADER_IMAGE.startswith(("http://", "https://")):
    st.image(HEADER_IMAGE, width=230)
else:
    st.write("🖼️")

st.title("Assistant IA - Diagnostic de Lésions Cutanées")

st.markdown(
    "Démonstration du **Bloc 05 (RNCP38616)** : Architecture découplée"
    " **FastAPI (Backend)** + **Streamlit (Frontend)** alimentée par un modèle"
    " PyTorch (ISIC 2019)."
)

st.markdown("---")

# URL de l'API FastAPI (par défaut en local)
API_URL = "http://localhost:8000"

# Zone de téléchargement d'image
uploaded_file = st.file_uploader(
    "Téléchargez une image de grain de beauté ou de lésion (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)


def type_lesion(classe):
    if "Malin" in classe or "précancéreux" in classe:
        return "Malin"
    return "Bénin"


if uploaded_file is not None:
    tab1, tab2 = st.tabs(["Prédiction binaire", "Prédiction multiclasses"])
    # ── Onglet Classe binaire ──────────────────────────────────────────────────────────────
    with tab1:
        st.subheader("Prédiction classe binaire")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Image soumise")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Résultat de l'analyse")

            if st.button("Lancer l'analyse du modèle", type="primary"):
                with st.spinner(
                    "Appel de l'API et traitement par le réseau de neurones..."
                ):
                    try:
                        # Préparation du fichier binaire pour la requête HTTP POST vers FastAPI
                        file = {
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type,
                            )
                        }

                        print("coucou 1")

                        # Envoi de la requête à l'API FastAPI
                        response = requests.post(
                            f"{API_URL}/predict/binaire", files=file
                        )

                        if response.status_code == 200:
                            result = response.json()
                            prediction = result["prediction"]
                            prob_malignant = result["probability_malignant"]
                            prob_benign = result["probability_benign"]

                            # Affichage visuel conditionnel selon le diagnostic
                            if prediction == "Malin":
                                st.error(
                                    f"🚨 Diagnostic : **{prediction}**"
                                )  # Alerte rouge pour le cas malin
                            else:
                                st.success(
                                    f"✅ Diagnostic : **{prediction}**"
                                )  # Vert pour le cas bénin

                            # Affichage des métriques de probabilité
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
                            st.error(
                                f"Erreur de l'API ({response.status_code}) : {response.text}"
                                f" {response.json().get('detail', 'Erreur inconnue')}"
                            )

                    except requests.exceptions.ConnectionError:
                        st.error(
                            "❌ Impossible de joindre l'API FastAPI. Vérifiez que le serveur"
                            " tourne bien sur `http://localhost:8000`."
                        )
                    except Exception as e:
                        st.error(f"Une erreur technique est survenue : {e}")

        # ── Onglet multi-Classes ──────────────────────────────────────────────────────────────
        with tab2:
            st.subheader("Prédiction multiclasses")
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Image soumise")
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True)

            with col2:
                st.subheader("Résultat de l'analyse")

                if st.button("Lancer l'analyse du modèle", type="primary"):
                    with st.spinner(
                        "Appel de l'API et traitement par le réseau de neurones..."
                    ):
                        try:
                            # Préparation du fichier binaire pour la requête HTTP POST vers FastAPI
                            file = {
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type,
                                )
                            }

                            # Envoi de la requête à l'API FastAPI
                            response = requests.post(
                                f"{API_URL}/predict/multi", files=file
                            )

                            if response.status_code == 200:
                                result = response.json()
                                predicted_class = result["predicted_class"]
                                predicted_class_index = result["predicted_class_index"]
                                confidence = result["confidence"]
                                probabilities = result["probabilities"]

                                # si predicted_class est dans la liste CLASSE_MALIGNES
                                if predicted_class_index in CLASSE_MALIGNES:
                                    st.error(
                                        f"🚨 Diagnostic : {CLASSE_FR_PATIENT[predicted_class]}"
                                        f" Prediction: **{confidence * 100:.2f}%**"
                                    )  # Alerte rouge pour le cas malin
                                else:
                                    st.success(
                                        f"✅ Diagnostic : {CLASSE_FR_PATIENT[predicted_class]}"
                                        f" Prediction: **{confidence * 100:.2f}%**"
                                    )  # Vert pour le cas bénin

                                data_list = []
                                for classe, prob in probabilities.items():
                                    print(
                                        f" {CLASSE_FR_PATIENT[classe]}: {prob * 100:.2f}%"
                                    )
                                    # Alimenter la liste temporaire
                                    data_list.append(
                                        {
                                            "classe": CLASSE_FR_PATIENT[classe],
                                            "confiance": round(prob * 100, 2),
                                            "type": (
                                                "Malin"
                                                if classe in DIAG_MALIN
                                                else "Bénin"
                                            ),
                                        }
                                    )

                                # Création du DataFrame d'un seul coup
                                df = pd.DataFrame(data_list)

                                # Tri décroissant
                                df = df.sort_values(
                                    by="confiance", ascending=False
                                ).reset_index(drop=True)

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

                            else:
                                st.error(
                                    f"Erreur de l'API ({response.status_code}) : {response.text}"
                                    f" {response.json().get('detail', 'Erreur inconnue')}"
                                )

                        except requests.exceptions.ConnectionError:
                            st.error(
                                "❌ Impossible de joindre l'API FastAPI. Vérifiez que le serveur"
                                " tourne bien sur `http://localhost:8000`."
                            )
                        except Exception as e:
                            st.error(f"Une erreur technique est survenue : {e}")
