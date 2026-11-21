from io import BytesIO
from fastapi import FastAPI, File, HTTPException, UploadFile
from contextlib import asynccontextmanager
from PIL import Image

import torch

from api.schemas import BinaryclassResponse, MulticlasseResponse
from dermascanair.train import detecter_materiel
from api.model.models import (
    load_multiclass_model,
    predict_binaryclass,
    predict_multiclass,
)
from src.dermascanair.constants import (
    DIAG_COLS,
    best_multi_model_full_path,
    best_binary_model_full,
)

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

models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    models["binaryclass"] = load_multiclass_model(
        num_classes=1, model_path=best_binary_model_full, device=DEVICE
    )
    models["multiclass"] = load_multiclass_model(
        num_classes=8, model_path=best_multi_model_full_path, device=DEVICE
    )
    yield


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
@app.post("/predict/binaire", response_model=BinaryclassResponse)
async def predict_binary_route(file: UploadFile = File(...)):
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

        result = predict_binaryclass(
            model=models["binaryclass"], image=image, device=DEVICE
        )
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de l'image : {str(e)}",
        )


# 6. Route principale de prédiction
@app.post("/predict/multi", response_model=MulticlasseResponse)
async def predict_multiclass_route(file: UploadFile = File(...)):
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
        result = predict_multiclass(
            model=models["multiclass"],
            image=image,
            class_names=DIAG_COLS,
            device=DEVICE,
        )

        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de l'image : {str(e)}",
        )
