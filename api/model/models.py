import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from api.preprocess.images import val_transform


def get_model(num_classes=1, freeze_backbone=True, pretrained=True):
    """Instancie un modèle EfficientNet-B0 adapté pour le dataset ISIC 2019.

    Args:
        num_classes (int): 1 pour une classification binaire (Bénin vs Malin), ou
          N pour du multi-classe.
        freeze_backbone (bool): Si True, gèle les couches convolutives (pour le
          Linear Probing initial).
        pretrained (bool): Utiliser ou non les poids pré-entraînés sur ImageNet.

    Returns:
        torch.nn.Module: Le modèle PyTorch configuré.
    """
    # 1. Chargement du backbone pré-entraîné
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)

    # 2. Gestion du gel des couches (Freezing) pour le Transfer Learning
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        print("🔒 [Models] Backbone EfficientNet gelé (Transfer Learning - Phase 1).")
    else:
        for param in model.parameters():
            param.requires_grad = True
        print("🔓 [Models] Backbone entièrement dégélé (Fine-Tuning global - Phase 2).")

    # 3. Adaptation de la tête de classification (Classifier Head)
    # EfficientNet possède un bloc séquentiel 'classifier' dont le second élément est la couche Linear.
    in_features = model.classifier[1].in_features

    if num_classes == 1:
        # Classification Binaire : 1 seule sortie (logit) avec BCEWithLogitsLoss
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True), nn.Linear(in_features, 1)
        )
    else:
        # Classification Multi-classe (ex: 8 classes ISIC 2019) avec CrossEntropyLoss
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes),
        )

    print(f"🎯 [Models] Tête de classification adaptée pour {num_classes} classe(s).")
    return model


def predict_image(model, image: bytes, device) -> dict:
    # Application des transformations PyTorch
    input_tensor = val_transform(image).unsqueeze(0).to(device)

    # Inférence avec le modèle PyTorch
    with torch.no_grad():
        output = model(input_tensor)
        probability = torch.sigmoid(output).item()  # Probabilité entre 0 et 1

    # Décision binaire (Seuil à 0.5)
    predicted_class = "Malin" if probability >= 0.5 else "Bénin"

    # Réponse JSON renvoyée au client
    return {
        "prediction": predicted_class,
        "probability_malignant": round(probability, 4),
        "probability_benign": round(1.0 - probability, 4),
    }
