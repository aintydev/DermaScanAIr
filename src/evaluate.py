import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)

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
    mel_index = 0
    mel_recall = recall_score(y_test, y_pred, labels=[mel_index], average=None)[0]
    print(f"Recall (Sensibilité) pour la classe MEL : {mel_recall * 100:.2f}%")
    
    print('\nRapport de classification :')
    print(
        classification_report(
            y_test, 
            y_pred, 
            labels=active_labels, 
            target_names=active_names, 
            zero_division=0
        )
    )
    
    cm = confusion_matrix(
        y_test, 
        y_pred, 
        labels=active_labels)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(cm, 
                annot=True, 
                fmt="d", 
                cmap="Blues",
                xticklabels=active_names,
                yticklabels=active_names,
                ax=ax)
    
    ax.set_xlabel("Prédit", fontweight='bold')
    ax.set_ylabel("Réel", fontweight='bold')
    ax.set_title(
        'Matrice de Confusion - Modèle de Classification',
        fontsize=12,
        fontweight='bold',
    )
    plt.tight_layout()
    return fig
