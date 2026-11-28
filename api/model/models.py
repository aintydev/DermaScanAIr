import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import (
    EfficientNet_B0_Weights,
    efficientnet_b0,
    convnext_tiny,
    ConvNeXt_Tiny_Weights,
    efficientnet_v2_s,
    EfficientNet_V2_S_Weights,
)
import torch.nn.functional as F

from api.preprocess.images import val_transform
from api.schemas import BinaryclassResponse, MulticlasseResponse
from utils.constants import IMAGES_PATH, BATCH_SIZE, df_splits_path, splits_path
from utils.dataset import load_data_splitted, MultiDataset


def get_models(
    num_classes: int = 8,
    freeze_backbone: bool = True,
    pretrained: bool = True,
    dropout_p: float = 0.3,
    torch_model: str = "eff_b0",
) -> nn.Module:
    """Instancie un modèle EfficientNet-B0 adapté pour le dataset ISIC 2019.

    Args:
        num_classes (int):2 pour une classification binaire (Bénin vs Malin), ou
          N pour du multi-classe.
        freeze_backbone (bool): Si True, gèle les couches convolutives (pour le
          Linear Probing initial).
        pretrained (bool): Utiliser ou non les poids pré-entraînés sur ImageNet.

    Returns:
        torch.nn.Module: Le modèle PyTorch configuré.
    """
    if num_classes == 2:
        out_features = 1
    else:
        out_features = num_classes

    # 1. Chargement du backbone pré-entraîné
    if torch_model == "eff_v2s":
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = efficientnet_v2_s(weights=weights)
        print("--------- [Model] EfficientNet_V2_S ---------------------------------")
    elif torch_model == "convnext_tiny":
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = convnext_tiny(weights=weights)
        print("--------- [Model] ConvNeXt_Tiny -------------------------------------")
    else:
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        print("--------- [Model] EfficientNet --------------------------------------")

    # 2. Gestion du gel des couches (Freezing) pour le Transfer Learning
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        print("🔒 Backbone gelé - Transfer Learning - Phase 1.----------------------")
        print("--------------------     LINEAR PROBING    --------------------------")
    else:
        for param in model.parameters():
            param.requires_grad = True
        print("🔓 [Models] Backbone entièrement dégélé - Phase 2--------------------")
        print("--------------------     FINE-TUNING       --------------------------")

    # 3. Adaptation de la tête de classification (Classifier Head)
    # EfficientNet possède un bloc séquentiel 'classifier' dont le second élément est la couche Linear.
    in_features = next(
        layer.in_features for layer in model.classifier if isinstance(layer, nn.Linear)
    )

    if torch_model == "convnext_tiny":
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout_p, inplace=True), nn.Linear(in_features, out_features)
        )
    else:
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=dropout_p, inplace=True), nn.Linear(in_features, out_features)
        )

    print(f"🎯 [Models] Tête de classification adaptée pour {out_features} classe(s).")
    return model


def load_multiclass_model(num_classes, model_path, torch_model, device):
    model = get_models(
        num_classes=num_classes, freeze_backbone=True, torch_model=torch_model
    ).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
    except FileNotFoundError as e:
        print(f"Erreur de chargement du modèle : {e}")

    print("Modèle image chargé.")
    return model


def predict_binaryclass(model, image, device) -> BinaryclassResponse:
    # Application des transformations PyTorch
    input_tensor = val_transform(image).unsqueeze(0).to(device)

    # Inférence avec le modèle PyTorch
    with torch.no_grad():
        output = model(input_tensor)
        probability = torch.sigmoid(output).item()  # Probabilité entre 0 et 1

    # Décision binaire (Seuil à 0.5)
    predicted_class = "Malin" if probability >= 0.5 else "Bénin"

    # Réponse JSON renvoyée au client
    return BinaryclassResponse(
        prediction=predicted_class,
        probability_malignant=round(probability, 4),
        probability_benign=round(1.0 - probability, 4),
    )


def get_predictions_and_targets(model, dataloader, device):
    model.eval()
    all_probs = []
    all_targets = []
    with torch.no_grad():
        for imgs, targets in dataloader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = F.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(targets.numpy())
    return np.concatenate(all_probs), np.concatenate(all_targets)


def predict_multiclass(
    num_classes,
    model,
    image,
    class_names,
    device,
) -> MulticlasseResponse:
    model.eval()
    input_tensor = val_transform(image).unsqueeze(0)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        logits = model(input_tensor)  # Forme : [1, num_classes]
        probs = torch.softmax(logits, dim=1).squeeze(0)  # Forme : [num_classes]

    # Classe la plus probable
    pred_idx = int(torch.argmax(probs).item())
    pred_class = class_names[pred_idx]
    pred_confidence = round(float(probs[pred_idx].item()), 4)

    # Probabilités pour chacune des classes (triées ou dans l'ordre des classes)
    probs_dict = {
        class_name: round(float(probs[i].item()), 4)
        for i, class_name in enumerate(class_names)
    }

    # Optimisation par ajustement des proba en sortie
    utiliser_pin_memory = device == "cuda"
    df_data, _ = load_data_splitted(df_splits_path, splits_path)
    _, _, df_val = (
        df_data["df_train"],
        df_data["df_test"],
        df_data["df_val"],
    )
    val_dataset = MultiDataset(df_val, img_dir=image, transform=val_transform)
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=utiliser_pin_memory,
    )

    val_probs, val_targets = get_predictions_and_targets(model, val_loader, device)

    # Optimisation : Ajuster dynamiquement l'impact de chaque classe pour maximiser l'Accuracy
    best_accuracy = 0.0
    best_multipliers = np.ones(num_classes)

    # Recherche aléatoire robuste de multiplicateurs de probabilités pour corriger le déséquilibre
    np.random.seed(42)
    for i in range(5000):
        multipliers = np.random.uniform(0.1, 5.0, size=num_classes)
        adjusted_preds = np.argmax(val_probs * multipliers, axis=1)
        acc = (adjusted_preds == val_targets).mean()
        if acc > best_accuracy:
            best_accuracy = acc
            best_multipliers = multipliers

    # Application des multiplicateurs (best_multipliers)
    probs_adjusted = probs * best_multipliers
    # Normalisation pour que la somme des probabilités ajustées soit égale à 1 (pour affichage)
    probs_adjusted_norm = probs_adjusted / np.sum(probs_adjusted)

    # Déterminer la classe prédite ajusté
    pred_idx_adj = int(np.argmax(probs_adjusted_norm))
    pred_class_adj = class_names[pred_idx]
    pred_adj_confidence = round(float(probs[pred_idx_adj].item()), 4)

    # Probabilités pour chacune des classes (triées ou dans l'ordre des classes)
    probs_adjusted_dict = {
        class_name: round(float(val_probs[i].item()), 4)
        for i, class_name in enumerate(class_names)
    }

    return MulticlasseResponse(
        predicted_class=pred_class,
        predicted_class_index=pred_idx,
        confidence=pred_confidence,
        probabilities=probs_dict,
        predicted_class_adj=pred_class_adj,
        predicted_class_adj_index=pred_idx_adj,
        confidence_adj=pred_adj_confidence,
        probabilities_adj=probs_adjusted_dict,
    )
