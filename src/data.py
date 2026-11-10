from pathlib import Path
import pandas as pd

### constantes
RANDOM_STATE = 42
DIAG_COLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]

FEATURES_NUM = ["age_approx"]
FEATURES_CAT = ["sex","anatom_site_general"]
FEATURES = FEATURES_NUM + FEATURES_CAT

CLASSE_MALIGNES = ["MEL", "BCC", "AK", "SCC"]

## Mapping des classes en français
CLASSE_FR_PATIENT = {
    "MEL": "Mélanome",                  # Mélanome (Malin - Danger élevé)
    "NV": "Grain de beauté",            # Nævus (Bénin)
    "BCC": "Cancer basocellulaire",     # Carcinome basocellulaire (Malin)
    "AK": "Kératose actinique",         # Kératose actinique (Considéré Malin/précancéreux en screening initial)
    "BKL": "Lésion cutanée bénigne",    # Kératose bénigne (Bénin)
    "DF": "Dermatofibrome",             # Dermatofibrome (Bénin)
    "VASC": "Lésion vasculaire",        # Lésion vasculaire (Bénin)
    "SCC": "Cancer épidermoïde"         # Carcinome épidermoïde (Malin)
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

def load_isic_metadata(
    metadata_training_gt_path: str = "",
    metadata_training_path: str = "",    
) -> pd.DataFrame:
    """
    Chargement des données à partir des fichiers csv et retourne un Dataframe

    Args:
        metadata_training_gt_path (str): Chemin vers le fichier CSV "training ground truth".
        metadata_training_path (str): Chemin vers le fichier CSV "training".
        
    Returns:
        pd.DataFrame: DataFrame contenant les données et le chemin de image pour chaque ligne.
    """
           
    # Chargement des métadonnées de vérité terrain et de métadonnées d'entraînement
    metadata_gt_df = pd.read_csv(metadata_training_gt_path)
    metadata_train_df = pd.read_csv(metadata_training_path)        
    
    ## concatenation des deux DataFrames sur la colonne "image"
    metadata_df = pd.merge(metadata_train_df, metadata_gt_df, on="image", how="left")

    # Add a new column for the image paths
    #metadata_df["image_path"] = metadata_df["image"].apply(
    #    lambda x: str(Path(img_dir) / f"{x}.jpg")
    #)

    return metadata_df