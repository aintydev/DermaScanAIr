import os, joblib
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset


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
    # metadata_df["image_path"] = metadata_df["image"].apply(
    #    lambda x: str(Path(img_dir) / f"{x}.jpg")
    # )

    return metadata_df


def load_data_splitted(df_splits_path, splits_path):
    # restaurer les données sauvegardées
    df_data = joblib.load(df_splits_path)
    df_data_splits = joblib.load(splits_path)

    return df_data, df_data_splits


class BinaryDataset(Dataset):
    def __init__(self, df, img_dir=None, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Récupération du chemin de l'image
        row = self.df.iloc[idx]
        img_name = row["image"]
        # Reconstruction du nom de l'image (extension .jpg supposée par défaut)
        # Récupération du chemin de l'image
        if self.img_dir is None:
            raise ValueError("img_dir doit être défini pour charger les images.")
        if not img_name.endswith(".jpg"):
            img_name = f"{img_name}.jpg"

        img_path = os.path.join(self.img_dir, img_name)

        # Chargement de l'image
        image = Image.open(img_path).convert("RGB")

        # Récupération du label binaire (0: Bénin, 1: Malin)
        label = float(self.df.loc[idx, "target_mal"])
        label_tensor = torch.tensor(label, dtype=torch.float32)

        # Application des transformations
        if self.transform:
            image = self.transform(image)

        return image, label_tensor


class MultiDataset(Dataset):
    def __init__(self, df, img_dir, transform=None, target_col="target"):
        """
        Dataset personnalisé pour la classification multi-classes d'images.

        Args:
            df (pd.DataFrame): DataFrame contenant les métadonnées (colonnes 'image' et target_col).
            img_dir (str): Répertoire racine contenant les images.
            transform (callable, optional): Transformations PyTorch à appliquer sur l'image.
            target_col (str): Nom de la colonne contenant le label de classe (0 à 7).
        """
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.target_col = target_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self.img_dir

        if isinstance(self.img_dir, str):
            img_name = row["image"]
            # Reconstruction du nom de l'image (extension .jpg supposée par défaut)
            # Récupération du chemin de l'image
            if self.img_dir is None:
                raise ValueError("img_dir doit être défini pour charger les images.")
            if not img_name.endswith(".jpg"):
                img_name = f"{img_name}.jpg"

            img_path = os.path.join(self.img_dir, img_name)
            # Chargement de l'image
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception as e:
                raise FileNotFoundError(
                    f"Impossible de charger l'image : {img_path}. Erreur : {e}"
                )

        # Application des transformations
        if self.transform:
            image = self.transform(image)

        # Extraction du label
        label = int(row[self.target_col])

        return image, torch.tensor(label, dtype=torch.long)


class TargetedAugmentedDataset(Dataset):
    def __init__(
        self, df, img_dir, standard_transform, strong_transform, minority_classes
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.standard_transform = standard_transform
        self.strong_transform = strong_transform
        self.minority_classes = (
            minority_classes  # Liste des indices des classes minoritaires
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = f"{self.img_dir}/{row['image']}.jpg"

        # Chargement de l'image
        image = Image.open(img_path).convert("RGB")
        target = int(row["target"])

        # Application ciblée de la transformation
        if target in self.minority_classes:
            # Classe minoritaire -> Augmentation forte
            x = self.strong_transform(image)
        else:
            # Classe majoritaire -> Augmentation classique / standard
            x = self.standard_transform(image)

        return x, torch.tensor(target, dtype=torch.long)


def get_sous_ensemble(df, target_col="target", n_per_class=500, random_state=42):
    """Extrait un sous-ensemble aléatoire du DataFrame avec un nombre

    maximal d'échantillons par classe.
    """
    sampled_dfs = []
    classes = df[target_col].unique()

    for cls in classes:
        class_df = df[df[target_col] == cls]
        # Si la classe a moins d'images que le quota demandé, on prend tout ce qui existe
        n = min(len(class_df), n_per_class)
        sampled_cls = class_df.sample(n=n, random_state=random_state)
        sampled_dfs.append(sampled_cls)

    # Concaténation et mélange (shuffle) global pour éviter d'avoir tous les bénins puis tous les malins
    subset_df = (
        pd.concat(sampled_dfs)
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )

    print("Sous-ensemble créé avec succès :" f" {len(subset_df)} images au total.")
    print(subset_df[target_col].value_counts())
    return subset_df
