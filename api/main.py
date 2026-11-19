from io import BytesIO
from fastapi import FastAPI, File, HTTPException, UploadFile
from contextlib import asynccontextmanager
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from api.schemas import ImageResponse
from src.train import detecter_materiel, val_transform
from api.models.models import get_model
from api.models.models import load_image_model, predict_image

# from src.constants import best_model_path

# 1. Initialisation de l'application FastAPI
app = FastAPI(
    title="ISIC Skin Lesion Classification API",
    description=(
        "API de Deep Learning pour la classification binaire (Bénin vs Malin)"
        " de lésions cutanées (Bloc 05 - RNCP38616)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# 2. Configuration du périphérique (CPU pour l'inférence en API par défaut)
DEVICE, PROFIL_AUTO, MATERIEL = detecter_materiel()

# 4. Chargement global du modèle au démarrage de l'API (évite de le recharger à chaque requête)
MODEL_PATH = "/app/models/best_binary_model.pth"
model = get_model(num_classes=1, freeze_backbone=True).to(DEVICE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    print(
        f"✅ Modèle chargé avec succès depuis {MODEL_PATH} sur le périphérique"
        f" {DEVICE}."
    )


# 5. Route de test (Health Check)
@app.get("/")
def home():
    return {
        "status": "Online",
        "message": (
            "Bienvenue sur l'API de classification des lésions cutanées ISIC 2019."
        ),
    }


# 6. Route principale de prédiction
@app.post("/predict", response_model=ImageResponse)
async def predict_lesion(file: UploadFile = File(...)):
    # Vérification du type de fichier
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Le fichier fourni n'est pas une image valide.",
        )

    try:
        # Lecture de l'image reçue en flux binaire
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")

        result = predict_image(model=model, image_bytes=image, device=DEVICE)
        return ImageResponse(**result)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de l'image : {str(e)}",
        )
