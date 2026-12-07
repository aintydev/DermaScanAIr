import os
from pathlib import Path

FILE_PATH = Path(__file__).resolve()
DEFAULT_ROOT = Path("/app") if Path("/app").exists() else FILE_PATH.parents[1]
DATASET_ROOT = FILE_PATH.parents[2]
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", DEFAULT_ROOT))

# Chemins principaux
DATASET_PATH = Path(os.getenv("DATASET_PATH", DATASET_ROOT / "DermaData"))
IMAGES_PATH = Path(os.getenv("IMAGES_PATH", DATASET_PATH / "raw/images"))
DATA_PROCESSED_PATH = Path(
    os.getenv("DATA_PROCESSED_PATH", PROJECT_ROOT / "data/processed")
)
MODELS_PATH = Path(os.getenv("MODELS_PATH", PROJECT_ROOT / "models"))

MODEL_BINARY_PATH = os.getenv(
    "MODEL_BINARY_PATH", MODELS_PATH / "best_binary_Eff_b0_full_v1.pth"
)
MODEL_BINARY_TORCH = os.getenv("MODEL_BINARY_TORCH", "eff_b0")
MODEL_MULTI_PATH = os.getenv(
    "MODEL_MULTI_PATH", MODELS_PATH / "best_multi_convnext_tiny_full.pth"
)
MODEL_MULTI_TORCH = os.getenv("MODEL_MULTI_TORCH", "convnext_tiny")

# Chemins des fichiers de données et splits
metadata_training_gt_path = Path(
    os.getenv(
        "METADATA_TRAINING_GT_PATH",
        DATASET_PATH / "raw/ISIC_2019_Training_GroundTruth.csv",
    )
)
metadata_training_path = Path(
    os.getenv(
        "METADATA_TRAINING_PATH",
        DATASET_PATH / "raw/ISIC_2019_Training_Metadata.csv",
    )
)
df_splits_path = Path(
    os.getenv("DF_SPLITS_PATH", DATA_PROCESSED_PATH / "df_splits.joblib")
)
best_multipliers_path = Path(
    os.getenv("DF_SPLITS_PATH", MODELS_PATH / "convnext_v5_multipliers.joblib")
)
splits_path = Path(os.getenv("SPLITS_PATH", DATA_PROCESSED_PATH / "splits.joblib"))
splits_images_path = Path(
    os.getenv("SPLITS_IMAGES_PATH", DATA_PROCESSED_PATH / "split_images.json")
)

# Chemins des modèles (.pth) alignés avec docker-compose.yml
best_binary_model_500 = Path(
    os.getenv("MODEL_BINARY_500_PATH", MODELS_PATH / "best_binary_model_500.pth")
)
best_binary_model_full = Path(
    os.getenv("MODEL_BINARY_PATH", MODELS_PATH / "best_binary_model_full.pth")
)
best_multi_model_500_path = Path(
    os.getenv("MODEL_MULTI_500_PATH", MODELS_PATH / "best_multi_model_500.pth")
)
best_multi_model_full_path = Path(
    os.getenv("MODEL_MULTI_PATH", MODELS_PATH / "best_multi_model_full.pth")
)

### constantes
RANDOM_STATE = 42
DIAG_COLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
DIAG_MALIN = ["MEL", "BCC", "AK", "SCC"]
CLASSE_MALIGNES = [0, 2, 3, 7]
MINORITY_IDX = [5, 6, 7, 3]
DIAG_BM = ["BENIN", "MALIN"]

FEATURES_NUM = ["age_approx"]
FEATURES_CAT = ["sex", "anatom_site_general"]
FEATURES = FEATURES_NUM + FEATURES_CAT

N_CLASSES = len(DIAG_BM)  # nombre de classes en sortie

# HYPERPARAMÈTRES
BATCH_SIZE = 32
EPOCHS_P1 = 5
EPOCHS_P2 = 10
LR = 1e-4
LR_LOW = 1e-5
IMG_SIZE = 224

## Mapping des classes en français
CLASSE_FR_PATIENT = {
    "MEL": "Mélanome",
    "NV": "Grain de beauté",
    "BCC": "Cancer basocellulaire",
    "AK": "Kératose actinique",
    "BKL": "Lésion cutanée bénigne",
    "DF": "Dermatofibrome",
    "VASC": "Lésion vasculaire",
    "SCC": "Cancer épidermoïde",
}

## mapping des localisations anatomiques en français
LOCALISATION_ANATOMIQUE_FR = {
    "anterior torso": "torse antérieur",
    "upper extremity": "membre supérieur",
    "posterior torso": "torse postérieur",
    "lower extremity": "membre inférieur",
    "lateral torso": "torse latéral",
    "head/neck": "tête/cou",
    "palms/soles": "paumes/plantes des pieds",
    "oral/genital": "zone orale/génitale",
}
