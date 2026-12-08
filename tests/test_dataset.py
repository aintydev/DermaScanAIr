from io import BytesIO
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from utils.dataset import BinaryDataset, MultiDataset, get_sous_ensemble


@pytest.fixture
def sample_dataframe():
    """Génère un DataFrame de test simulé."""
    return pd.DataFrame(
        {
            "image": ["img_001", "img_002", "img_003", "img_004"],
            "target_mal": [0.0, 1.0, 0.0, 1.0],
            "target": [0, 1, 2, 0],
        }
    )


@pytest.fixture
def tmp_img_dir(tmp_path, sample_dataframe):
    """Crée des fichiers images temporaires (.jpg) dans un dossier de test."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for name in sample_dataframe["image"]:
        img = Image.new("RGB", (32, 32), color=(200, 100, 50))
        img.save(img_dir / f"{name}.jpg")
    return str(img_dir)


def test_binary_dataset_len_and_getitem(sample_dataframe, tmp_img_dir):
    dataset = BinaryDataset(df=sample_dataframe, img_dir=tmp_img_dir)
    assert len(dataset) == len(sample_dataframe)

    image_tensor, label = dataset[0]
    assert isinstance(label, torch.Tensor)
    assert label.dtype == torch.float32
    assert label.item() == 0.0


def test_binary_dataset_raises_without_img_dir(sample_dataframe):
    dataset = BinaryDataset(df=sample_dataframe, img_dir=None)
    with pytest.raises(ValueError, match="img_dir doit être défini"):
        _ = dataset[0]


def test_multi_dataset_getitem(sample_dataframe, tmp_img_dir):
    dataset = MultiDataset(
        df=sample_dataframe, img_dir=tmp_img_dir, target_col="target"
    )
    assert len(dataset) == len(sample_dataframe)

    _, label = dataset[1]
    assert isinstance(label, torch.Tensor)
    assert label.dtype == torch.long
    assert label.item() == 1


def test_get_sous_ensemble():
    df = pd.DataFrame(
        {
            "image": [f"img_{i}" for i in range(20)],
            "target": [0] * 10 + [1] * 10,
        }
    )
    subset = get_sous_ensemble(df, target_col="target", n_per_class=3, random_state=42)
    assert len(subset) == 6
    assert (subset["target"] == 0).sum() == 3
    assert (subset["target"] == 1).sum() == 3
