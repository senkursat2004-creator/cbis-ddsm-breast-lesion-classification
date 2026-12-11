"""
CBIS-DDSM 4 Sınıflı Meme Lezyonu Sınıflandırması - PyTorch Dataset & DataLoader
==============================================================================
Bu modül:
1. data_prep.py tarafından üretilen train.csv, val.csv ve test.csv dosyalarını okur.
2. Gri tonlamalı mamografi ROI görüntülerini ImageNet ağırlıklarıyla uyumlu
   3 kanallı (RGB) formatta açar ve 224x224 boyutuna getirir.
3. Yalnızca eğitim setine anatomik yapıyı koruyan veri artırma (Data Augmentation)
   uygular: yatay çevirme, küçük açılı döndürme (±12°), hafif öteleme (%5) ve
   kontrollü yakınlaştırma (%90-%110). Dikey çevirme ve agresif kontrast
   bozulmalarından kaçınılır.
4. Doğrulama ve test setlerine yalnızca boyutlandırma + ImageNet normalizasyonu uygular.
5. Eğitim setinden hesaplanan sınıf ağırlıklarını (class_weights.json) PyTorch
   tensörü olarak yükler.

Test için çalıştırma:
    python dataset.py --splits-dir data/splits --batch-size 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

CLASS_NAMES: Dict[int, str] = {
    0: "Benign Mass",
    1: "Malignant Mass",
    2: "Benign Calcification",
    3: "Malignant Calcification",
}


def get_transforms(
    image_size: int = 224,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Eğitim ve doğrulama/test dönüşüm (transform) hatlarını döndürür.

    Eğitim seti:
        - Resize(224, 224)
        - RandomHorizontalFlip(p=0.5)
        - RandomAffine(degrees=12, translate=(0.05, 0.05), scale=(0.90, 1.10))
        - ToTensor + ImageNet Normalize
    Doğrulama & Test seti:
        - Resize(224, 224)
        - ToTensor + ImageNet Normalize
    """
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=15,
                translate=(0.06, 0.06),
                scale=(0.88, 1.12),
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=0,
            ),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


class CBISDDSMDataset(Dataset):
    """CBIS-DDSM kırpılmış ROI görüntüleri için PyTorch Dataset sınıfı."""

    def __init__(
        self,
        csv_path: Path | str,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Split CSV dosyası bulunamadı: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        required_cols = {"image_path", "label"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"{self.csv_path} dosyasında eksik sütunlar: {missing}")

        self.image_paths = self.df["image_path"].astype(str).tolist()
        self.labels = self.df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # Mamografiler gri tonlamalıdır; ImageNet önceden eğitilmiş ağlar için RGB (3 kanal) okunur.
        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def load_class_weights(
    splits_dir: Path | str = "data/splits",
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """data_prep.py tarafından kaydedilen eğitim seti sınıf ağırlıklarını yükler."""
    weights_path = Path(splits_dir) / "class_weights.json"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Sınıf ağırlıkları dosyası bulunamadı: {weights_path}")

    with open(weights_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    weights = torch.tensor(data["weights_ordered"], dtype=torch.float32)
    if device is not None:
        weights = weights.to(device)
    return weights


def create_dataloaders(
    splits_dir: Path | str = "data/splits",
    batch_size: int = 16,
    image_size: int = 224,
    num_workers: int = 2,
    pin_memory: Optional[bool] = None,
) -> Dict[str, DataLoader]:
    """Train, Val ve Test DataLoader sözlüğünü oluşturur."""
    splits_path = Path(splits_dir)
    train_tf, eval_tf = get_transforms(image_size=image_size)

    datasets = {
        "train": CBISDDSMDataset(splits_path / "train.csv", transform=train_tf),
        "val": CBISDDSMDataset(splits_path / "val.csv", transform=eval_tf),
        "test": CBISDDSMDataset(splits_path / "test.csv", transform=eval_tf),
    }

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    use_persistent = num_workers > 0

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=use_persistent,
            drop_last=False,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=use_persistent,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=use_persistent,
        ),
    }
    return loaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CBIS-DDSM DataLoader hızlı doğrulama testi.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loaders = create_dataloaders(
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
    )
    weights = load_class_weights(args.splits_dir)

    print(f"CUDA mevcut mu : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU            : {torch.cuda.get_device_name(0)}")
    print(f"Sınıf ağırlıkları: {weights.tolist()}\n")

    for split_name, loader in loaders.items():
        images, labels = next(iter(loader))
        print(
            f"[{split_name:5s}] Toplam: {len(loader.dataset):4d} | "
            f"Batch: {tuple(images.shape)} ({images.dtype}) | "
            f"Min/Max: {images.min():.2f}/{images.max():.2f} | "
            f"Etiketler: {labels.tolist()[:8]}"
        )


if __name__ == "__main__":
    main()
