import os, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from torch.utils.data import DataLoader

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms

# sources du projet
from src.constants import (
    DIAG_COLS,
    DIAG_BM,
    CLASSE_MALIGNES,
    RANDOM_STATE,
    CLASSE_FR_PATIENT,
    LOCALISATION_ANATOMIQUE_FR,
    FEATURES,
    FEATURES_CAT,
    FEATURES_NUM,
    BATCH_SIZE,
    metadata_training_gt_path,
    metadata_training_path,
    df_splits_path,
    splits_path,
    splits_images_path,
    models_path,
    images_path,
    dataset_path,
    data_processed_path,
)
from src.train import (
    detecter_materiel,
    fixer_seed,
    get_binary_model,
    train_full_model,
    val_transform,
    train_transform,
    get_binary_model,
)
from src.dataset import (
    ISICDataset,
    BinaryDataset,
    get_sous_ensemble,
    load_isic_metadata,
    load_data_splitted,
)

DEVICE, PROFIL_AUTO, MATERIEL = detecter_materiel()
# Pour forcer un profil : FT_PROFIL=PETIT (ou MOYEN, GRAND) dans l'environnement
PROFIL = os.environ.get("FT_PROFIL", PROFIL_AUTO).upper()

fixer_seed()

# restaurer les données
df_data, df_data_splits = load_data_splitted(df_splits_path, splits_path)


def lancer_api():
    print(
        "🚀 Démarrage de l'écosystème MLOps (FastAPI Backend + Streamlit"
        " Frontend)..."
    )

    # 1. Lancement de l'API FastAPI avec Uvicorn via un sous-processus
    api_process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
    )

    print("⏳ Initialisation de l'API et chargement du modèle PyTorch en" " mémoire...")
    time.sleep(
        3
    )  # Laisse le temps à l'API de démarrer et charger le .pth avant Streamlit

    # 2. Lancement de l'interface utilisateur Streamlit
    ui_process = subprocess.Popen(["streamlit", "run", "app_ui.py"])

    print("\n✅ Tout est en ligne !")
    print("👉 Documentation de l'API (Swagger) : http://127.0.0.1:8000/docs")
    print("👉 Application Streamlit : S'ouvre automatiquement dans votre navigateur")
    print("💡 Appuyez sur Ctrl+C dans ce terminal pour tout éteindre proprement.\n")

    try:
        # Maintient le script actif tant que les sous-processus tournent
        api_process.wait()
        ui_process.wait()
    except KeyboardInterrupt:
        print("\n🛑 Arrêt des services demandé...")
        api_process.terminate()
        ui_process.terminate()
        print("✅ Services arrêtés avec succès. Au revoir !")


if __name__ == "__main__":
    lancer_api()
