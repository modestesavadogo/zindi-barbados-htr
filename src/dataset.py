"""PyTorch Dataset + bucketed collate for variable-width HTR line images."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocess import load_and_enhance, resize_to_height, pad_to_width
from vocab import CharTokenizer


class LineDataset(Dataset):
    def __init__(self, csv_path: str, image_dir: str, tokenizer: CharTokenizer | None,
                 target_height: int = 64, max_width: int = 2048):
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.tokenizer = tokenizer  # None for test (no labels)
        self.target_height = target_height
        self.max_width = max_width

    def __len__(self):
        return len(self.df)

    def _load_image(self, image_id: str) -> np.ndarray:
        img = load_and_enhance(f"{self.image_dir}/{image_id}.jpg")
        img = resize_to_height(img, self.target_height, self.max_width)
        return img.astype(np.float32) / 255.0

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row["ID"]
        img = self._load_image(image_id)
        if self.tokenizer is not None:
            label = self.tokenizer.encode(str(row["Target"]))
            return img, label, image_id
        return img, None, image_id

    def widths(self):
        """Precompute resized widths cheaply is expensive (needs image load); instead
        approximate bucket order externally via file size or just sort during first pass."""
        raise NotImplementedError


def collate_fn(batch):
    imgs, labels, ids = zip(*batch)
    max_w = max(im.shape[1] for im in imgs)
    height = imgs[0].shape[0]
    padded = np.stack([pad_to_width(im, max_w, pad_value=1.0) for im in imgs])
    img_tensor = torch.from_numpy(padded).unsqueeze(1).float()  # (B, 1, H, W)

    if labels[0] is None:
        return img_tensor, None, None, list(ids)

    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    flat_labels = torch.tensor([c for l in labels for c in l], dtype=torch.long)
    return img_tensor, flat_labels, label_lengths, list(ids)
