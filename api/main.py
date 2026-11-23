import os
from contextlib import asynccontextmanager
from io import BytesIO
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from api.model.models import (
    load_multiclass_model,
    predict_binaryclass,
    predict_multiclass,
)
from api.schemas import BinaryclassResponse, MulticlasseResponse
from src.dermascanair.constants import DIAG_COLS
from src.dermascanair.train import detecter_materiel

# 2. Configuration du périphérique (CPU pour l'inférence en API par défaut)
DEVICE, PROFIL_AUTO, MATERIEL = detecter_materiel()

models = {}

MODEL_BINARY_PATH = os.getenv("MODEL_BINARY_PATH")
MODEL_BINARY_TORCH = os.getenv("MODEL_BINARY_TORCH")
MODEL_MULTI_PATH = os.getenv("MODEL_MULTI_PATH")
MODEL_MULTI_TORCH = os.getenv("MODEL_MULTI_TORCH")


@asynccontextmanager
async def lifespan(app: FastAPI):
    models["binaryclass"] = load_multiclass_model(
        num_classes=2,
        model_path=MODEL_BINARY_PATH,
        device=DEVICE,
        torch_model=MODEL_BINARY_TORCH,
    )
    models["multiclass"] = load_multiclass_model(
        num_classes=8,
        model_path=MODEL_MULTI_PATH,
        device=DEVICE,
        torch_model=MODEL_MULTI_TORCH,
    )
    yield
    models.clear()


app = FastAPI(
    title="ISIC Skin Lesion Classification API",
    description=(
        "API de Deep Learning pour la classification (Binaire et Multiclasses)"
        " de lésions cutanées (Bloc 05 - RNCP38616)."
    ),
    version="1.0.0",
    lifespan=lifespan,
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


@app.get("/config")
def get_models_config():
    """
    Expose les variables d'architecture et de configuration utilisées par l'API.
    """
    return {
        "model_binary_torch": MODEL_BINARY_TORCH,
        "model_multi_torch": MODEL_MULTI_TORCH,
    }


# 6. Route principale de prédiction
@app.post("/predict/binaire", response_model=BinaryclassResponse)
async def predict_binary_route(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Le fichier fourni n'est pas une image valide.",
        )

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
        return predict_binaryclass(
            model=models["binaryclass"], image=image, device=DEVICE
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de l'image : {str(e)}",
        )


# 6. Route principale de prédiction
@app.post("/predict/multi", response_model=MulticlasseResponse)
async def predict_multiclass_route(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Le fichier fourni n'est pas une image valide.",
        )

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
        return predict_multiclass(
            model=models["multiclass"],
            image=image,
            class_names=DIAG_COLS,
            device=DEVICE,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de l'image : {str(e)}",
        )
