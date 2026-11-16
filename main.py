from torch.utils.data import DataLoader
from src.dataset import ISICDataset
from src.data import train_transform, val_transform

# --- Instantiation ---
# Assuming train_df, val_df are your saved pandas DataFrames
train_dataset = ISICDataset(
    df=train_df, img_dir="/path/to/images/", transform=train_transform
)
val_dataset = ISICDataset(
    df=val_df, img_dir="/path/to/images/", transform=val_transform
)

# --- DataLoaders ---
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True
)
