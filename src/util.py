import os, random
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torch.utils.tensorboard import SummaryWriter

from sklearn.metrics import roc_auc_score

from tqdm import tqdm

from src.data import IMG_SIZE, RANDOM_STATE


def detecter_materiel():
    """Renvoie (device, profil, description) selon la machine."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_go = props.total_memory / 1024**3
        profil = "GRAND" if vram_go >= 20 else "MOYEN"
        return "cuda", profil, f"GPU {props.name} ({vram_go:.0f} Go de VRAM)"
    if torch.backends.mps.is_available():
        return "mps", "MOYEN", "GPU Apple (MPS)"
    return "cpu", "PETIT", f"CPU seul ({os.cpu_count()} threads)"


def fixer_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Transformations pour le train (avec Data Augmentation) et la validation
train_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

val_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def get_binary_model(freeze_backbone=True):
    # Chargement d'un modèle pré-entraîné performant et léger
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)

    # 2. Geler (freeze) tout le backbone si demandé
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        print(
            "-> Backbone gelé : Seule la tête de classification sera entraînée"
            " initialement."
        )

    # Remplacement de la tête de classification pour une sortie binaire (1 neurone)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True), nn.Linear(in_features, 1)
    )
    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(dataloader, desc="Entraînement"):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)  # [Batch_size, 1]

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(dataloader.dataset)


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            # Application de la sigmoïde pour obtenir des probabilités entre 0 et 1
            preds = torch.sigmoid(outputs)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Calcul de l'AUC-ROC (métrique clé en médical)
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except:
        auc = 0.0

    return epoch_loss, auc, all_preds, all_labels


class EarlyStopping:
    """Gère l'arrêt anticipé de l'entraînement si la métrique ne s'améliore plus."""

    def __init__(self, patience=3, mode="max", delta=0.001):
        """Args:

        patience (int): Nombre d'époques à attendre sans amélioration.
        mode (str): 'max' si on cherche à maximiser la métrique (ex: AUC), 'min'
        pour une loss.
        delta (float): Seuil minimum d'amélioration pour réinitialiser le
        compteur.
        """
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, current_score):
        if self.mode == "max":
            score = current_score
            improved = self.best_score is None or score > self.best_score + self.delta
        else:  # mode 'min' (pour la loss)
            score = -current_score
            improved = self.best_score is None or score > self.best_score + self.delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            print(
                f"⚠️ EarlyStopping : Pas d'amélioration ({self.counter}/{self.patience})"
            )
            if self.counter >= self.patience:
                self.early_stop = True


def train_full_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    epochs=10,
    patience=3,
    model_save_path="best_binary_model.pth",
):
    """Boucle d'entraînement complète avec suivi, checkpointing et early stopping."""

    # 1. Initialisation de TensorBoard (génère un dossier 'runs/')
    writer = SummaryWriter(log_dir="runs/binary_experiment")

    # 2. On arrete si on peut
    early_stopping = EarlyStopping(
        patience=patience, mode="max"
    )  # On maximise l'AUC-ROC de validation
    best_val_auc = 0.0

    # 3. Ajout d'un Learning Rate Scheduler (réduit le LR de moitié si l'AUC stagne pendant 2 époques)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history = {"train_loss": [], "val_loss": [], "val_auc": []}

    for epoch in range(epochs):
        print(f"\n--- Époque {epoch + 1}/{epochs} ---")

        # --- 4. PHASE D'ENTRAÎNEMENT ---
        train_epoch_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # --- 5. PHASE DE VALIDATION ---
        val_epoch_loss, val_auc, _, _ = evaluate(model, val_loader, criterion, device)

        # Enregistrement des métriques dans l'historique
        history["train_loss"].append(train_epoch_loss)
        history["val_loss"].append(val_epoch_loss)
        history["val_auc"].append(val_auc)

        print(
            f"Résultats -> Train Loss: {train_epoch_loss:.4f} | Val Loss:"
            f" {val_epoch_loss:.4f} | Val AUC: {val_auc:.4f}"
        )

        # --- 6. Enregistrement TensorBoard ---
        writer.add_scalar("Loss/Train", train_epoch_loss, epoch)
        writer.add_scalar("Loss/Val", val_epoch_loss, epoch)
        writer.add_scalar("Metrics/Val_AUC", val_auc, epoch)
        writer.add_scalar("Learning_Rate", optimizer.param_groups[0]["lr"], epoch)

        # --- 7. Mise à jour du Scheduler ---
        scheduler.step(
            val_auc
        )  # Le scheduler analyse l'AUC pour décider de baisser le LR ou non

        # --- 8. CHECKPOINTING & EARLY STOPPING ---
        # Sauvegarde si c'est le meilleur modèle
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), model_save_path)
            print(f"💾 Nouveau meilleur modèle sauvegardé ! (AUC: {val_auc:.4f})")

        # Vérification de l'Early Stopping
        early_stopping(val_auc)
        if early_stopping.early_stop:
            print(
                "\n🛑 Early stopping déclenché : Arrêt anticipé de l'entraînement pour"
                " éviter le surapprentissage."
            )
            break

    writer.close()

    print(
        f"\nEntraînement terminé. Meilleur AUC de validation atteint :"
        f" {best_val_auc:.4f}"
    )
    return history
