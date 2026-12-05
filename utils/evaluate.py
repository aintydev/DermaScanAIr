import matplotlib.pyplot as plt
import numpy as np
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

from utils.constants import DIAG_COLS


def evaluate_model(model, X_test, y_test, diag, target_names_dict):
    """Métriques clés + matrice de confusion.

    Contexte médical : privilégier la balanced accuracy / sensibilité plutôt que
    l'accuracy brute.
    """
    y_pred = model.predict(X_test)

    print(f"Balanced accuracy : {balanced_accuracy_score(y_test, y_pred):.3f}")
    print(f"F1 (macro)        : {f1_score(y_test, y_pred, average='macro'):.3f}")

    active_labels = np.unique(np.concatenate([y_test, y_pred]))
    active_names = [target_names_dict[diag[i]] for i in active_labels]

    # Recherche dynamique de la classe MEL si présente
    if "MEL" in diag:
        mel_index = list(diag).index("MEL")
        if mel_index in active_labels:
            mel_recall = recall_score(
                y_test, y_pred, labels=[mel_index], average="macro", zero_division=0
            )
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
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(np.arange(len(active_names)), labels=active_names)
    ax.set_yticks(np.arange(len(active_names)), labels=active_names)
    threshold = cm.max() / 2 if cm.size else 0
    for row in range(cm.shape[0]):
        for column in range(cm.shape[1]):
            ax.text(
                column,
                row,
                f"{cm[row, column]:d}",
                ha="center",
                va="center",
                color="white" if cm[row, column] > threshold else "black",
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

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).cpu().numpy()

            all_preds.extend(probs)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()
    binary_preds = (all_preds >= 0.5).astype(int)

    auc = roc_auc_score(all_labels, all_preds)
    print("=== TEST SET EVALUATION ===")
    print(f"Test AUC-ROC Score : {auc:.4f}\n")

    print("Classification Report:")
    print(
        classification_report(
            all_labels,
            binary_preds,
            target_names=["Benign (0)", "Malignant (1)"],
            zero_division=0,
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    cm = confusion_matrix(all_labels, binary_preds)
    image = axes[0].imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=axes[0])
    axes[0].set_xticks([0, 1], labels=["Benign", "Malignant"])
    axes[0].set_yticks([0, 1], labels=["Benign", "Malignant"])
    threshold = cm.max() / 2 if cm.size else 0
    for row in range(cm.shape[0]):
        for column in range(cm.shape[1]):
            axes[0].text(
                column,
                row,
                f"{cm[row, column]:d}",
                ha="center",
                va="center",
                color="white" if cm[row, column] > threshold else "black",
            )
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    fpr, tpr, _ = roc_curve(all_labels, all_preds)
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
    """Évalue un modèle de Deep Learning sur un DataLoader de test.

    Prend en charge l'évaluation multiclasse (8 classes) en calculant
    l'AUC-ROC en mode OVR et retourne la matrice de confusion ainsi que le
    rapport de classification.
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

    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
        print("=== ÉVALUATION DU MODÈLE (8 CLASSES) ===")
        print(f"Test AUC-ROC (Macro OVR) : {auc:.4f}")
    except Exception as e:
        print(f"Erreur lors du calcul de l'AUC-ROC : {e}")
        auc = None

    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy : {acc:.4f}\n")

    cr = classification_report(
        all_labels, all_preds, target_names=DIAG_COLS, zero_division=0
    )
    print("Rapport de classification détaillé :")
    print(cr)

    cm = confusion_matrix(all_labels, all_preds)

    return {
        "auc": auc,
        "accuracy": acc,
        "confusion_matrix": cm,
        "classification_report": cr,
    }
