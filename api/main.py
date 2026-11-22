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


@asynccontextmanager
async def lifespan(app: FastAPI):

    multi_model_path = os.getenv("MODEL_MULTI_PATH")
    binary_model_path = os.getenv("MODEL_BINARY_PATH")
    torch_model = os.getenv("TORCH_MODEL")
    models["binaryclass"] = load_multiclass_model(
        num_classes=1,
        model_path=binary_model_path,
        device=DEVICE,
        torch_model=torch_model,
    )
    models["multiclass"] = load_multiclass_model(
        num_classes=8,
        model_path=multi_model_path,
        device=DEVICE,
        torch_model=torch_model,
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
