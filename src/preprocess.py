"""Image preprocessing for line-level HTR: grayscale, CLAHE, aspect-preserving resize."""
import cv2
import numpy as np


def load_and_enhance(path: str) -> np.ndarray:
    """Load an image, convert to grayscale, apply CLAHE for faded ink / aged paper."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def resize_to_height(img: np.ndarray, target_height: int = 64, max_width: int = 1024) -> np.ndarray:
    """Resize preserving aspect ratio to a fixed height, capping width."""
    h, w = img.shape[:2]
    scale = target_height / h
    new_w = min(max_width, max(1, round(w * scale)))
    resized = cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return resized


def pad_to_width(img: np.ndarray, target_width: int, pad_value: int = 255) -> np.ndarray:
    """Right-pad a (H, W) image to target_width for batching."""
    h, w = img.shape[:2]
    if w >= target_width:
        return img[:, :target_width]
    pad = np.full((h, target_width - w), pad_value, dtype=img.dtype)
    return np.concatenate([img, pad], axis=1)


def preprocess_line(path: str, target_height: int = 64, max_width: int = 1024) -> np.ndarray:
    """Full pipeline: load -> CLAHE -> resize -> normalize to [0, 1]."""
    img = load_and_enhance(path)
    img = resize_to_height(img, target_height, max_width)
    return img.astype(np.float32) / 255.0
