from io import BytesIO
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.util import detecter_materiel, val_transform
from src.data import models_path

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
device, PROFIL_AUTO, MATERIEL = detecter_materiel()


# 3. Fonction pour reconstruire l'architecture du modèle
def get_binary_model():
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True), nn.Linear(in_features, 1)
    )
    return model


# 4. Chargement global du modèle au démarrage de l'API (évite de le recharger à chaque requête)
MODEL_PATH = (
    models_path + "best_binary_model.pth"
)  # Assurez-vous que le fichier est accessible
model = get_binary_model()

try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    print(
        f"✅ Modèle chargé avec succès depuis {MODEL_PATH} sur le périphérique"
        f" {device}."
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
        input_tensor = transform(image).unsqueeze(0).to(device)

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
