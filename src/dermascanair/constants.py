from pathlib import Path

PROJECT_ROOT = Path.cwd().parent
# Chemins
dataset_path = PROJECT_ROOT / "DermaData"
images_path = PROJECT_ROOT / "DermaData/raw/images"
data_processed_path = PROJECT_ROOT / "DermaScanAIr/data/processed"
models_path = PROJECT_ROOT / "DermaScanAIr/models"

metadata_training_gt_path = dataset_path / "raw/ISIC_2019_Training_GroundTruth.csv"
metadata_training_path = dataset_path / "raw/ISIC_2019_Training_Metadata.csv"
df_splits_path = data_processed_path / "df_splits.joblib"
splits_path = data_processed_path / "splits.joblib"
splits_images_path = data_processed_path / "split_images.json"
best_binary_model_500 = models_path / "best_binary_model_500.pth"
best_binary_model_full = models_path / "best_binary_model_full.pth"

best_multi_model_500_path = models_path / "best_multi_model_500.pth"
best_multi_model_full_path = models_path / "best_multi_model_full.pth"

### constantes
RANDOM_STATE = 42
DIAG_COLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
DIAG_MALIN = ["MEL", "BCC", "AK", "SCC"]
CLASSE_MALIGNES = [0, 2, 3, 7]
MINORITY_IDX = [3, 5, 6, 7]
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
