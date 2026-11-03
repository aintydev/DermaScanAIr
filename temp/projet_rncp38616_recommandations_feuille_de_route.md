# Projet de Certification RNCP38616 (IA)
## Analyse Comparative et Feuille de Route Opérationnelle (Blocs 03, 04 & 05)

---

## 1. Synthèse de l'Orientation Stratégique

Pour maximiser la valeur du projet face au jury de certification RNCP38616, le choix du jeu de données est déterminant. L'analyse comparative entre **RSNA Pneumonia** et **ISIC 2019** met en évidence l'intérêt du second pour traiter une problématique clinique et technique complète.

### Tableau Comparatif des Datasets

| Critère Évalué | RSNA Pneumonia | ISIC 2019 (Recommandé) |
| :--- | :--- | :--- |
| **Problématique** | Classification Binaire ($0/1$) | Classification Multiclasse (8-9 pathologies) |
| **Type de Données** | Image seule | **Multimodal** (Images dermoscopiques + Métadonnées tabulaires) |
| **Prétraitement & EDA (Bloc 03)** | Standard (Resize, Scaling) | Avancé (Filtering *DullRazor*, gestion de métadonnées, imputation) |
| **Modélisation (Bloc 04)** | CNN Binaire basique | Fusion Multimodale (CNN/ViT + Machine Learning Tabulaire) |
| **Démo & UX (Bloc 05)** | Diagnostic Binaire simple | Tableau de bord de prédiction probabiliste + Explicabilité (Grad-CAM) |

---

## 2. Feuille de Route par Bloc d'Évaluation

---

### BLOC 03 : Data Engineering, EDA & Nettoyage

**Objectif :** Prouver la capacité à maîtriser le traitement, le nettoyage et la traçabilité de données brutes complexes.

#### Étape 1 : Analyse Exploratoire des Données (EDA)
* **Visualisation & Statistique :** Quantifier le déséquilibre des classes (ex: ratio Mélanome vs Nævus).
* **Analyse des métadonnées :** Inspection des distributions de l'âge, du sexe et des sites anatomiques.
* **Détection des artefacts :** Identification des artefacts visuels (poils, réflexions, bulles d'air).

#### Étape 2 : Pipeline de Prétraitement
* **Traitement d'images :** Redimensionnement ($224 \times 224$ ou $299 \times 299$), normalisation des canaux RGB, suppression d'artefacts (ex: filtres de morphologie pour les poils).
* **Traitement des métadonnées :** Encodage des variables catégorielles (One-Hot Encoding avec `sparse_output=False` pour les tableaux NumPy/DataFrames), imputation des valeurs manquantes (`SimpleImputer`).

#### Étape 3 : Partitionnement Anti-Leakage (Règle d'or Medical AI)
* **Découpage par groupe / stratification :** Séparation des données `Train / Val / Test` basée sur `lesion_id` ou `patient_id` pour garantir qu'aucune donnée d'un même patient ne soit présente à la fois dans le Train et le Test.
* **Outil :** `StratifiedGroupKFold` ou `GroupShuffleSplit` de Scikit-Learn.

#### Étape 4 : Baselines de Référence
1. **Baseline 0 (Zéro-R) :** Prédiction de la classe majoritaire.
2. **Baseline Tabulaire :** Modelisation XGBoost ou Random Forest uniquement sur les métadonnées patient (âge, sexe, zone anatomique).
3. **Baseline Feature Extraction :** Extraction de caractéristiques avec un réseau pré-entraîné gelé (*ResNet18*) couplé à une Régression Logistique ou SVM.

---

### BLOC 04 : Modélisation Avancée (Deep Learning)

**Objectif :** Développer, comparer et évaluer des architectures performantes adaptées à la classification multiclasse.

#### Étape 1 : Architectures Deep Learning (Vision)
* Expérimentation avec du *Transfer Learning* : **ResNet50**, **EfficientNet-B4**, **ConvNeXt**.
* Gestion du déséquilibre de classe : Utilisation de pertes adaptées (*Weighted Cross-Entropy* ou *Focal Loss*) et de techniques d'augmentation de données (Albumentations).

#### Étape 2 : Fusion Multimodale (Architecture Recommandée)
* **Branche Image :** Extraction de caractéristiques visuelles via un CNN/ViT.
* **Branche Tabulaire :** Traitement des métadonnées via un perceptron multicouche (MLP).
* **Concaténation :** Fusion des représentations pour la classification finale.

#### Étape 3 : Métriques d'Évaluation
* Évaluation via : Matrice de confusion, Balanced Accuracy, F1-Score Macro et ROC-AUC One-vs-Rest (OvR).

---

### BLOC 05 : Industrialisation, Déploiement & MLOps

**Objectif :** Transformer le prototype en une application conteneurisée, portable et maintenable.

#### Étape 1 : Structure & Qualité Logicielle
Structure modulaire du projet :
```text
pneumoscan_ai/ (ou dermoscan_ai/)
│
├── src/
│   ├── preprocessing.py   # Transformations reproductibles
│   └── inference.py       # Moteur de prédiction
│
├── api/
│   └── main.py            # Backend FastAPI (REST API)
│
├── app/
│   └── frontend.py        # Frontend Streamlit (UI/UX)
│
├── Dockerfile             # Conteneurisation de l'application
├── docker-compose.yml     # Orchestration Multi-services (API + App)
└── pyproject.toml         # Gestionnaire de dépendances (Poetry)
```

#### Étape 2 : API REST (FastAPI)
* Point d'entrée `/predict` recevant l'image et les champs tabulaires JSON.
* Traitement de la requête et réponse JSON formatée avec les probabilités par classe.

#### Étape 3 : Interface Utilisateur (Streamlit)
* Formulaire d'upload de la lésion dermoscopique et saisie des informations du patient.
* Visualisation des probabilités par classe et intégration d'une brique d'explicabilité (**Grad-CAM**).

#### Étape 4 : Conteneurisation & Reproductibilité
* Encapsulation des services via `Docker` et orchestration via `docker-compose`.
* Suivi des expérimentations avec **MLflow**.