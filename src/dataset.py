import os
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class ISICDataset(Dataset):

  def __init__(self, df, img_dir=None, transform=None):
    """Args:

        df (pd.DataFrame): DataFrame containing the dataset records.
        img_dir (str, optional): Root directory where images are stored.
        transform (callable, optional): Torchvision transforms to apply to
        images.
    """
    self.df = df.reset_index(drop=True)
    self.img_dir = img_dir
    self.transform = transform

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    # 1. Get the image path
    img_path = self.df.loc[idx, "image_path"]  # Adjust column name if needed
    if self.img_dir and not os.path.isabs(img_path):
      img_path = os.path.join(self.img_dir, img_path)

    # 2. Load image using PIL and ensure RGB format
    try:
      image = Image.open(img_path).convert("RGB")
    except Exception as e:
      raise RuntimeError(f"Error loading image at {img_path}: {e}")

    # 3. Get the label (Binary: 0 for Benign, 1 for Malignant)
    label = self.df.loc[idx, "target"]  # Adjust column name if needed
    # Use torch.float32 for BCEWithLogitsLoss, or torch.long for CrossEntropyLoss
    label = torch.tensor(label, dtype=torch.float32)

    # 4. Apply transformations (Data Augmentation / Normalization)
    if self.transform:
      image = self.transform(image)

    return image, label