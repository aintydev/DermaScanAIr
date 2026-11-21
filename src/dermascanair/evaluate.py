import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch

from src.dermascanair.constants import DIAG_COLS


def evaluate_model(model, X_test, y_test, diag, target_names_dict):
    """Métriques clés + matrice de confusion. Contexte médical : privilégier
    la balanced accuracy / sensibilité plutôt que l'accuracy brute."""

    y_pred = model.predict(X_test)

    print(f"Balanced accuracy : {balanced_accuracy_score(y_test, y_pred):.3f}")
    print(f"F1 (macro)        : {f1_score(y_test, y_pred, average='macro'):.3f}")

    active_labels = np.unique(np.concatenate([y_test, y_pred]))
    # Récupération uniquement des noms français correspondants
    active_names = [target_names_dict[diag[i]] for i in active_labels]

    # Calcul spécifique du recall pour la classe MEL
    if "MEL" in diag:
        mel_index = list(diag).index("MEL")
        if mel_index in active_labels:
            mel_recall = recall_score(
                y_test, y_pred, labels=[mel_index], average=None, zero_division=0
            )[0]
            print(f"Recall (Sensibilité) pour la classe MEL : {mel_recall * 100:.2f}%")
    print("\nRapport de classification :")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=active_labels,
            target_names=active_names,
            zero_division=0,
        )
    )
    cm = confusion_matrix(y_test, y_pred, labels=active_labels)

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=active_names,
        yticklabels=active_names,
        ax=ax,
    )

    ax.set_xlabel("Prédit", fontweight="bold")
    ax.set_ylabel("Réel", fontweight="bold")
    ax.set_title(
        "Matrice de Confusion - Modèle de Classification",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    return fig


def evaluate_model_binaire(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    # 1. Inference over the entire test loader
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            # Forward pass
            outputs = model(images)
            # Apply sigmoid to convert logits to probabilities [0, 1]
            probs = torch.sigmoid(outputs).cpu().numpy()

            all_preds.extend(probs)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()
    binary_preds = (all_preds >= 0.5).astype(int)

    # 2. Compute Metrics
    auc = roc_auc_score(all_labels, all_preds)
    print(f"=== TEST SET EVALUATION ===")
    print(f"Test AUC-ROC Score : {auc:.4f}\n")

    print("Classification Report:")
    print(
        classification_report(
            all_labels, binary_preds, target_names=["Benign (0)", "Malignant (1)"]
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Confusion Matrix ---
    cm = confusion_matrix(all_labels, binary_preds)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[0],
        xticklabels=["Benign", "Malignant"],
        yticklabels=["Benign", "Malignant"],
    )
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    # --- ROC Curve ---
    fpr, tpr, thresholds = roc_curve(all_labels, all_preds)
    axes[1].plot(
        fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc:.3f})"
    )
    axes[1].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("Receiver Operating Characteristic (ROC)")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    return fig


def evaluate_model_dl(model, test_loader, device):
    """
    Évalue un modèle de Deep Learning sur un DataLoader de test.
    Prend en charge l'évaluation multiclasse (8 classes) en calculant l'AUC-ROC en mode OVR
    et retourne la matrice de confusion ainsi que le rapport de classification.
    """
    model.eval()
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.argmax(all_probs, axis=1)

    # 1. Calcul de l'AUC-ROC Multiclasse
    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
        print("=== ÉVALUATION DU MODÈLE (8 CLASSES) ===")
        print(f"Test AUC-ROC (Macro OVR) : {auc:.4f}")
    except Exception as e:
        print(f"Erreur lors du calcul de l'AUC-ROC : {e}")
        auc = None

    # 2. Calcul de l'Accuracy
    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy : {acc:.4f}\n")

    # 3. Récupération des noms de classes
    target_names = DIAG_COLS

    # 4. Rapport de classification détaillé
    print("Rapport de classification détaillé :")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    # 5. Calcul de la matrice de confusion
    cm = confusion_matrix(all_labels, all_preds)

    return {"auc": auc, "accuracy": acc, "confusion_matrix": cm}
