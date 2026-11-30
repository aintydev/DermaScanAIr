import os, random
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, WeightedRandomSampler
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score

from tqdm import tqdm

# Importations depuis vos modules personnalisés
from utils.dataset import (
    BinaryDataset,
    MultiDataset,
    TargetedAugmentedDataset,
    load_data_splitted,
    get_sous_ensemble,
)
from api.preprocess.images import val_transform, train_transform, strong_train_transform
from api.model.models import get_models
from utils.constants import (
    RANDOM_STATE,
    best_binary_model_500,
    IMAGES_PATH,
    df_splits_path,
    splits_path,
    LR_LOW,
    LR,
    BATCH_SIZE,
    MINORITY_IDX,
)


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


DEVICE, PROFIL_AUTO, MATERIEL = detecter_materiel()


def train_one_epoch(num_classes, model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(dataloader, desc="Entraînement"):
        images = images.to(device)
        if num_classes == 2:
            labels = labels.to(device).unsqueeze(1)  # [Batch_size, 1]
        else:
            labels = labels.to(device).long()

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(dataloader.dataset)


def evaluate(num_classes, model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation"):
            images = images.to(device)
            if num_classes == 2:
                labels = labels.to(device).unsqueeze(1)
            else:
                labels = labels.to(device).long()

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            # Application de la sigmoïde pour obtenir des probabilités entre 0 et 1
            if num_classes == 2:
                preds = torch.sigmoid(outputs)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            else:
                preds = torch.softmax(outputs, dim=1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    if num_classes == 2:
        preds_arr = np.array(all_preds)
        labels_arr = np.array(all_labels)
    else:
        preds_arr = np.concatenate(all_preds, axis=0)
        labels_arr = np.concatenate(all_labels, axis=0)

    # Calcul de l'AUC-ROC (métrique clé en médical)
    try:
        if num_classes == 2:
            auc = roc_auc_score(labels_arr, preds_arr)
        else:
            auc = roc_auc_score(
                labels_arr, preds_arr, multi_class="ovr", average="macro"
            )
    except:
        auc = 0.0

    return epoch_loss, auc, preds_arr, labels_arr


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


# La Focal Loss réduit l'impact des exemples faciles (comme les nombreux cas de NV - Grains de beauté) et force le modèle à se concentrer sur les cas difficiles ou sous-représentés (comme SCC ou AK).
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        """
        alpha: Tenseur de poids pour chaque classe (optionnel, de taille num_classes).
        gamma: Facteur de focalisation (focusing parameter). Plus gamma est élevé,
               plus on pénalise les erreurs sur les classes difficiles.
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Calculer le log_softmax classique
        log_prob = F.log_softmax(inputs, dim=-1)
        prob = torch.exp(log_prob)

        # Rassembler les log-probabilités de la classe cible
        log_prob_target = log_prob.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(
            -1
        )
        prob_target = prob.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        # Calcul du terme focal (1 - p_t)^gamma
        focal_weight = (1.0 - prob_target) ** self.gamma
        loss = -focal_weight * log_prob_target

        # Appliquer les poids de classe alpha si fournis
        if self.alpha is not None:
            # S'assurer que les poids de classe sont sur le bon device
            alpha_device = self.alpha.to(inputs.device)
            alpha_weight = alpha_device.gather(dim=-1, index=targets)
            loss = alpha_weight * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


def build_criterion(
    labels: np.ndarray | torch.Tensor,
    num_classes: int = 2,
    device: str | torch.device = "cpu",
    use_class_weights: bool = True,
) -> nn.Module:
    """Instancie la fonction de perte adaptée :

    - num_classes == 2 : BCEWithLogitsLoss (avec pos_weight optionnel)
    - num_classes > 2  : CrossEntropyLoss (avec weight par classe optionnel)
    """
    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy()
    else:
        labels_np = np.asarray(labels)

    labels_int = labels_np.astype(np.int64).flatten()

    if not use_class_weights:
        return nn.BCEWithLogitsLoss()

    # --- Cas 1 : Classification binaire ---
    if num_classes == 2:
        num_negatives = np.count_nonzero(labels_int == 0)
        num_positives = np.count_nonzero(labels_int == 1)
        pos_weight_val = num_negatives / max(num_positives, 1)
        pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # --- Cas 2 : Classification multi-classe ---
    counts = np.bincount(labels_int, minlength=num_classes)
    safe_counts = np.maximum(counts, 1)
    weights = counts.sum() / (num_classes * safe_counts)
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight_tensor)


def train_full_model(
    num_classes,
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
    model_name = os.path.splitext(os.path.basename(model_save_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", f"{model_name}_{timestamp}")
    writer = SummaryWriter(log_dir=log_dir)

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
            num_classes, model, train_loader, criterion, optimizer, device
        )

        # --- 5. PHASE DE VALIDATION ---
        val_epoch_loss, val_auc, _, _ = evaluate(
            num_classes, model, val_loader, criterion, device
        )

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


def train(
    num_classes: int = 2,
    device: str | torch.device = "cpu",
    models_path: str = str(best_binary_model_500),
    torch_model: str = "eff_b0",
    subset: int = 500,
    fullset: bool = False,
    df_train: pd.DataFrame = pd.DataFrame(None),
    df_val: pd.DataFrame = pd.DataFrame(None),
    epochs_p1: int = 5,
    epochs_p2: int = 10,
):
    print(f"🚀 Utilisation du périphérique : {device}")

    utiliser_pin_memory = device == "cuda"
    target_col = "target_mal" if num_classes == 2 else "target"

    # Instanciation des Datasets
    if fullset:
        train_subset_df = df_train
        val_subset_df = df_val
    else:
        train_subset_df = get_sous_ensemble(
            df_train, target_col=target_col, n_per_class=subset
        )
        val_subset_df = get_sous_ensemble(
            df_val, target_col=target_col, n_per_class=subset // 4
        )

    if num_classes == 2:
        train_dataset = BinaryDataset(
            df_train, img_dir=str(IMAGES_PATH), transform=train_transform
        )
        val_dataset = BinaryDataset(
            df_val, img_dir=str(IMAGES_PATH), transform=val_transform
        )

        # 1. Count negative (Benign = 0) and positive (Malignant = 1) samples
        num_negatives = (df_train["target_mal"] == 0).sum()
        num_positives = (df_train["target_mal"] == 1).sum()

        # 2. Calculate the ratio
        pos_weight_value = num_negatives / num_positives

        # 3. Convert to a PyTorch tensor of shape [1] and move it to your device (GPU/CPU)
        pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32).to(DEVICE)

        print(f"Benign cases (0): {num_negatives}")
        print(f"Malignant cases (1): {num_positives}")
        print(f"Computed pos_weight: {pos_weight_value:.4f}")

        # 4. Initialize BCEWithLogitsLoss with the pos_weight
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # Instanciation des DataLoaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=2,
            pin_memory=utiliser_pin_memory,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=utiliser_pin_memory,
        )

    else:
        train_dataset = TargetedAugmentedDataset(
            df=train_subset_df,
            img_dir=IMAGES_PATH,
            standard_transform=train_transform,
            strong_transform=strong_train_transform,
            minority_classes=MINORITY_IDX,
        )
        val_dataset = MultiDataset(
            val_subset_df, img_dir=IMAGES_PATH, transform=val_transform
        )
        # --- GESTION DU DÉSÉQUILIBRE DE CLASSES ---
        # Calculer les poids pour chaque classe (inverse de la fréquence)
        targets = train_subset_df["target"].to_numpy(dtype=np.int64)
        class_sample_count = np.array(
            [len(np.where(targets == t)[0]) for t in np.unique(targets)]
        )
        weight = 1.0 / class_sample_count
        samples_weight = np.array([weight[t] for t in targets])

        samples_weight = torch.from_numpy(samples_weight).double()
        sampler = WeightedRandomSampler(samples_weight.tolist(), len(samples_weight))

        # Instanciation des DataLoaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=2,
            pin_memory=utiliser_pin_memory,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=utiliser_pin_memory,
        )
        # S'assurer que le critère utilisé est bien notre Focal Loss définie précédemment
        class_weights_tensor = torch.FloatTensor(weight).to(DEVICE)
        criterion = FocalLoss(alpha=class_weights_tensor, gamma=2.0, reduction="mean")

    # --- INITIALISATION DU MODÈLE, LOSS ET OPTIMISEUR ---
    # Phase 1 : Backbone gelé (Linear Probing)
    model = get_models(
        num_classes=num_classes, freeze_backbone=True, torch_model=torch_model
    ).to(device)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=1e-4,
    )

    start_time_p1 = time.time()

    train_full_model(
        num_classes=num_classes,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs_p1,  # 3 à 5 époques suffisent pour la phase 1
        patience=2,
        model_save_path=models_path,
    )

    # Phase 2 : Fine Tuning
    # DÉGELER TOUTES LES COUCHES DU MODÈLE
    model.load_state_dict(torch.load(models_path, map_location=device))

    # S'assurer que TOUT est dégelé
    for param in model.parameters():
        param.requires_grad = True

    # NOUVEL OPTIMISEUR avec un Learning Rate BEAUCOUP PLUS FAIBLE
    # C'est crucial pour ne pas "casser" les poids pré-entraînés avec de trop grosses mises à jour.
    optimizer = optim.AdamW(model.parameters(), lr=LR_LOW, weight_decay=1e-4)

    train_full_model(
        num_classes=num_classes,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs_p2,  # Un peu plus d'époques pour converger finement
        patience=3,  # Early stopping pour s'arrêter au meilleur moment
        model_save_path=models_path,  # Met à jour le meilleur modèle global
    )

    end_time_p1 = time.time()
    training_time_p1 = (end_time_p1 - start_time_p1) / 60

    print(f"\n--- Phase 1 terminée en {training_time_p1:.2f} minutes ! ---")


if __name__ == "__main__":

    # --- 2. CHARGEMENT DES DATAFRAMES ---
    # (Exemple : vos dataframes sauvegardés à la fin du Bloc 03)
    try:
        df_data, _ = load_data_splitted(df_splits_path, splits_path)
        df_train, _, df_val = (
            df_data["df_train"],
            df_data["df_test"],
            df_data["df_val"],
        )

        train(
            num_classes=2,
            device=DEVICE,
            models_path=str(best_binary_model_500),
            df_train=df_train,
            df_val=df_val,
        )

    except FileNotFoundError:
        print(
            "❌ Erreur : Les dataframes d'entraînement ou de validation sont introuvables."
        )
