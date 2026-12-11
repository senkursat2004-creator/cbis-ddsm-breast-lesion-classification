"""
CBIS-DDSM 4 Sınıflı Meme Lezyonu Sınıflandırması - Derin Öğrenme Modelleri
=========================================================================
Bu modül proje kapsamında karşılaştırılacak üç transfer öğrenme mimarisini içerir:
1. DenseNet121          (ImageNet önceden eğitilmiş temel model)
2. EfficientNetB0       (ImageNet önceden eğitilmiş hafif temel model)
3. DenseNet121 + CBAM   (DenseBlock çıkışlarına Channel + Spatial Attention eklenmiş model)

Hızlı doğrulama testi:
    python models.py
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import (
    DenseNet121_Weights,
    EfficientNet_B0_Weights,
)


SUPPORTED_MODELS = ("densenet121", "efficientnet_b0", "densenet121_cbam")


class ChannelAttention(nn.Module):
    """CBAM Kanal Dikkati (Channel Attention) bloğu (Woo et al., 2018)."""

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(in_channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Paylaşımlı MLP (1x1 konvolüsyonlarla uygulanır)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """CBAM Uzamsal Dikkat (Spatial Attention) bloğu (Woo et al., 2018)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("SpatialAttention kernel_size 3 veya 7 olmalıdır.")
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        pooled = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(pooled))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel Attention -> Spatial Attention)."""

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        spatial_kernel: int = 7,
    ) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class DenseNet121CBAM(nn.Module):
    """
    DenseNet121 özellik çıkarım katmanlarına (her DenseBlock sonrasına)
    CBAM dikkat modülü entegre edilmiş 4 sınıflı sınıflandırma modeli.

    DenseNet121 önceden eğitilmiş ağırlıkları eksiksiz korunur;
    4 farklı uzamsal ölçekte (56x56, 28x28, 14x14, 7x7) kanal ve uzamsal dikkat uygulanır.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        dropout: float = 0.2,
        cbam_reduction: int = 16,
    ) -> None:
        super().__init__()
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.densenet121(weights=weights)
        feats = backbone.features

        # Giriş bloğu (Conv0 -> Norm0 -> ReLU0 -> Pool0)
        self.stem = nn.Sequential(feats.conv0, feats.norm0, feats.relu0, feats.pool0)

        # DenseBlock 1..4 ve Transition 1..3 + her blok sonrası CBAM
        self.denseblock1 = feats.denseblock1
        self.cbam1 = CBAM(256, reduction=cbam_reduction)
        self.transition1 = feats.transition1

        self.denseblock2 = feats.denseblock2
        self.cbam2 = CBAM(512, reduction=cbam_reduction)
        self.transition2 = feats.transition2

        self.denseblock3 = feats.denseblock3
        self.cbam3 = CBAM(1024, reduction=cbam_reduction)
        self.transition3 = feats.transition3

        self.denseblock4 = feats.denseblock4
        self.norm5 = feats.norm5
        self.cbam4 = CBAM(1024, reduction=cbam_reduction)

        in_features = backbone.classifier.in_features  # 1024
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)

        x = self.denseblock1(x)
        x = self.cbam1(x)
        x = self.transition1(x)

        x = self.denseblock2(x)
        x = self.cbam2(x)
        x = self.transition2(x)

        x = self.denseblock3(x)
        x = self.cbam3(x)
        x = self.transition3(x)

        x = self.denseblock4(x)
        x = self.norm5(x)
        x = F.relu(x, inplace=True)
        x = self.cbam4(x)

        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_densenet121(
    num_classes: int = 4,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Önceden eğitilmiş DenseNet121 (4 sınıflı çıkış katmanı ile)."""
    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_efficientnet_b0(
    num_classes: int = 4,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Önceden eğitilmiş EfficientNetB0 (4 sınıflı çıkış katmanı ile)."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(
    model_name: str,
    num_classes: int = 4,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """İsme göre ilgili transfer öğrenme modelini oluşturur."""
    key = model_name.strip().lower()
    if key == "densenet121":
        return build_densenet121(
            num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    if key == "efficientnet_b0":
        return build_efficientnet_b0(
            num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    if key == "densenet121_cbam":
        return DenseNet121CBAM(
            num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    raise ValueError(
        f"Desteklenmeyen model adı: '{model_name}'. "
        f"Seçenekler: {', '.join(SUPPORTED_MODELS)}"
    )


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Modelin (toplam, eğitilebilir) parametre sayısını döndürür."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.randn(2, 3, 224, 224, device=device)

    print(f"Test cihazı: {device}")
    for name in SUPPORTED_MODELS:
        model = build_model(name, num_classes=4, pretrained=False).to(device)
        model.eval()
        with torch.no_grad():
            logits = model(dummy_input)
        total_p, train_p = count_parameters(model)
        print(
            f"[{name:16s}] Çıkış: {tuple(logits.shape)} | "
            f"Parametre: {total_p:,} (Eğitilebilir: {train_p:,})"
        )
