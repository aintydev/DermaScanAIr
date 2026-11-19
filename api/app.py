from io import BytesIO
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.train import detecter_materiel, val_transform
from src.models import get_binary_model

# from src.constants import best_model_path

# 1. Initialisation de l'application FastAPI
app = FastAPI(
    title="ISIC Skin Lesion Classification API",
    description=(
        "API de Deep Learning pour la classification binaire (Bénin vs Malin)"
        " de lésions cutanées (Bloc 05 - RNCP38616)."
    ),
    version="1.0.0",
)

# 2. Configuration du périphérique (CPU pour l'inférence en API par défaut)
DEVICE, PROFIL_AUTO, MATERIEL = detecter_materiel()


# 3. Fonction pour reconstruire l'architecture du modèle
# model = get_binary_model(num_classes=1, freeze_backbone=False)
# model.load_state_dict(torch.load("best_binary_model.pth", map_location=DEVICE))
# model.eval()


# 4. Chargement global du modèle au démarrage de l'API (évite de le recharger à chaque requête)
MODEL_PATH = "/app/models/best_binary_model.pth"
model = get_binary_model(num_classes=1, freeze_backbone=True).to(DEVICE)

try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    print(
        f"✅ Modèle chargé avec succès depuis {MODEL_PATH} sur le périphérique"
        f" {DEVICE}."
    )
except Exception as e:
    print(
        f"⚠️ Attention : Impossible de charger le modèle ({e}). Assurez-vous que"
        f" '{MODEL_PATH}' existe."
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
@app.post("/predict")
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

        # Application des transformations PyTorch
        input_tensor = val_transform(image).unsqueeze(0).to(DEVICE)

        # Inférence avec le modèle PyTorch
        with torch.no_grad():
            output = model(input_tensor)
            probability = torch.sigmoid(output).item()  # Probabilité entre 0 et 1

        # Décision binaire (Seuil à 0.5)
        predicted_class = "Malin" if probability >= 0.5 else "Bénin"

        # Réponse JSON renvoyée au client
        return {
            "filename": file.filename,
            "prediction": predicted_class,
            "probability_malignant": round(probability, 4),
            "probability_benign": round(1.0 - probability, 4),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de l'image : {str(e)}",
        )
