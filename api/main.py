import os
from contextlib import asynccontextmanager
from io import BytesIO
import logging
import time
from fastapi import FastAPI, File, HTTPException, UploadFile, Request
from PIL import Image


from api.model.models import (
    load_multiclass_model,
    predict_binaryclass,
    predict_multiclass,
)
from api.schemas import BinaryclassResponse, MulticlasseResponse
from api.preprocess.images import val_transform
from utils.constants import DIAG_COLS
from utils.train import detecter_materiel

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("dermascanair.api")

# Configuration du périphérique (CPU pour l'inférence en API par défaut)
DEVICE, PROFIL_AUTO, MATERIEL = detecter_materiel()

models = {}


MODEL_BINARY_TORCH = os.getenv("MODEL_BINARY_TORCH")
MODEL_MULTI_TORCH = os.getenv("MODEL_MULTI_TORCH")
MODEL_BINARY_PATH = os.getenv("MODEL_BINARY_PATH")
MODEL_MULTI_PATH = os.getenv("MODEL_MULTI_PATH")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Démarrage de l'API sur %s (%s) — chargement des modèles...",
        DEVICE,
        MATERIEL,
    )
    logger.info(
        "MODEL_BINARY_PATH=%s | MODEL_MULTI_PATH=%s",
        MODEL_BINARY_PATH,
        MODEL_MULTI_PATH,
    )

    try:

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
        logger.info("Modèles chargés avec succès.")
    except Exception:
        logger.exception("Échec du chargement des modèles au démarrage.")
        raise

    yield
    logger.info("Arrêt de l'API et libération des modèles.")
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


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "%s %s -> %s (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.exception(
            "Erreur non gérée sur %s %s après %.1f ms",
            request.method,
            request.url.path,
            elapsed_ms,
        )
        raise


# 5. Route de test (Health Check)
@app.get("/")
def home():
    return {
        "status": "Online",
        "message": (
            "Bienvenue sur l'API de classification des lésions cutanées DERMASCANAIR."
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
        "model_multi_version": MODEL_MULTI_PATH,
    }


# 6. Route de prédiction classe binaire
@app.post("/predict/binaire", response_model=BinaryclassResponse)
async def predict_binary_route(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        logger.warning(
            "Type de fichier rejeté sur /predict/binaire : filename=%s, content_type=%s",
            file.filename,
            file.content_type,
        )
        raise HTTPException(
            status_code=400,
            detail="Le fichier fourni n'est pas une image valide.",
        )
    start = time.perf_counter()
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
        result = predict_binaryclass(
            model=models["binaryclass"],
            image=image,
            decision_threshold=0.65,
            device=DEVICE,
        )
        result = BinaryclassResponse.model_validate(result)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Prédiction binaire OK | fichier=%s | pred=%s | durée=%.1f ms",
            file.filename,
            result.prediction,
            elapsed_ms,
        )
        return result
    except Exception as e:
        logger.exception(
            "Erreur lors de la prédiction binaire pour le fichier %s", file.filename
        )
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de l'image : {str(e)}",
        )


# 6. Route de prédiction multiclasse
@app.post("/predict/multi", response_model=MulticlasseResponse)
async def predict_multiclass_route(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        logger.warning(
            "Type de fichier rejeté sur /predict/multi : filename=%s, content_type=%s",
            file.filename,
            file.content_type,
        )
        raise HTTPException(
            status_code=400,
            detail="Le fichier fourni n'est pas une image valide.",
        )

    start = time.perf_counter()

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
        result = predict_multiclass(
            model=models["multiclass"],
            image=image,
            class_names=DIAG_COLS,
            decision_threshold=0.65,
            device=DEVICE,
        )
        result = MulticlasseResponse.model_validate(result)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Prédiction multiclasse OK | fichier=%s | classe=%s | conf=%.2f%% |"
            " durée=%.1f ms",
            file.filename,
            result.predicted_class,
            (result.confidence * 100),
            elapsed_ms,
        )
        return result
    except Exception as e:
        logger.exception(
            "Erreur lors de la prédiction multiclasse pour le fichier %s",
            file.filename,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de l'image : {str(e)}",
        )
