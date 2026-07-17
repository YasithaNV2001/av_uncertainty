"""Data loading for GTSRB (in-distribution) and SVHN (OOD), plus corruption
transforms used in the aleatoric-uncertainty experiment."""

import random

import numpy as np
import torch
from torch.utils.data import Dataset, random_split
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

SEED = 42
IMG_SIZE = 32
NUM_CLASSES = 43
DATA_ROOT = "./data"
NORM_MEAN = (0.5, 0.5, 0.5)
NORM_STD = (0.5, 0.5, 0.5)

CORRUPTION_TYPES = ("gaussian_noise", "blur", "occlusion")
SEVERITIES = (1, 2, 3, 4, 5)

# Deterministic per-severity parameters.
_NOISE_STD = {1: 0.04, 2: 0.08, 3: 0.12, 4: 0.18, 5: 0.25}
_BLUR_KERNEL = {1: 3, 2: 5, 3: 7, 4: 9, 5: 11}
_BLUR_SIGMA = {1: 0.6, 2: 1.0, 3: 1.6, 4: 2.2, 5: 3.0}
_OCCLUSION_FRAC = {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.30, 5: 0.45}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Resize + to-tensor only (values in [0, 1]) -- used as the base for corruption,
# so noise/blur/occlusion are applied before normalization.
raw_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

normalize = transforms.Normalize(NORM_MEAN, NORM_STD)

full_transform = transforms.Compose([raw_transform, normalize])


def denormalize(img):
    """Undo `normalize` for visualization. img: tensor [C, H, W] or [N, C, H, W]."""
    mean = torch.tensor(NORM_MEAN).view(-1, 1, 1)
    std = torch.tensor(NORM_STD).view(-1, 1, 1)
    return (img * std + mean).clamp(0, 1)


def get_gtsrb_datasets(root=DATA_ROOT, val_fraction=0.15, seed=SEED):
    """Returns (train_subset, val_subset, test_dataset), all normalized."""
    train_full = datasets.GTSRB(root=root, split="train", download=True, transform=full_transform)
    test = datasets.GTSRB(root=root, split="test", download=True, transform=full_transform)

    n_val = int(len(train_full) * val_fraction)
    n_train = len(train_full) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(train_full, [n_train, n_val], generator=generator)
    return train_set, val_set, test


def get_gtsrb_test_raw(root=DATA_ROOT):
    """GTSRB test set without normalization (values in [0, 1]) -- used as the
    base for corruption and for building visualization figures."""
    return datasets.GTSRB(root=root, split="test", download=True, transform=raw_transform)


def get_svhn_ood(root=DATA_ROOT):
    return datasets.SVHN(root=root, split="test", download=True, transform=full_transform)


def get_svhn_raw(root=DATA_ROOT):
    return datasets.SVHN(root=root, split="test", download=True, transform=raw_transform)


def apply_corruption(img, corruption_type, severity, generator=None):
    """img: tensor [C, H, W] in [0, 1]. Returns a corrupted tensor in [0, 1]."""
    if generator is None:
        generator = torch.Generator()

    if corruption_type == "gaussian_noise":
        std = _NOISE_STD[severity]
        noise = torch.randn(img.shape, generator=generator) * std
        return (img + noise).clamp(0, 1)

    if corruption_type == "blur":
        k = _BLUR_KERNEL[severity]
        sigma = _BLUR_SIGMA[severity]
        return TF.gaussian_blur(img, kernel_size=[k, k], sigma=[sigma, sigma])

    if corruption_type == "occlusion":
        frac = _OCCLUSION_FRAC[severity]
        c, h, w = img.shape
        side = max(1, min(int(round((frac * h * w) ** 0.5)), h, w))
        top = 0 if h == side else torch.randint(0, h - side + 1, (1,), generator=generator).item()
        left = 0 if w == side else torch.randint(0, w - side + 1, (1,), generator=generator).item()
        img = img.clone()
        img[:, top:top + side, left:left + side] = 0.0
        return img

    raise ValueError(f"Unknown corruption type: {corruption_type}")


class CorruptedDataset(Dataset):
    """Wraps a raw (unnormalized) GTSRB dataset, applying a fixed corruption
    type/severity per index deterministically, then normalizing."""

    def __init__(self, raw_dataset, corruption_type, severity, seed=SEED):
        assert corruption_type in CORRUPTION_TYPES
        assert severity in SEVERITIES
        self.raw = raw_dataset
        self.corruption_type = corruption_type
        self.severity = severity
        self.seed = seed

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, idx):
        img, label = self.raw[idx]
        generator = torch.Generator().manual_seed(self.seed * 100003 + idx)
        img = apply_corruption(img, self.corruption_type, self.severity, generator)
        img = normalize(img)
        return img, label
