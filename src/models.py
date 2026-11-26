"""Modeller: MLP (alt sınır) ve öğrenci CNN (kendi tasarımımız).

Öğretmen ResNet-50, Adım 3'te bu dosyaya eklenecek.
"""
from __future__ import annotations

import torch
from torch import nn

from src.data import NUM_CLASSES


class MLP(nn.Module):
    """En basit karşılaştırma modeli: uzamsal yapıyı hiç kullanmaz.

    Görüntü önce 28×28'e küçültülür (ortalama havuzlama), sonra düz bir vektöre açılır
    (3·28·28 = 2352 sayı) ve tam bağlantılı katmanlardan geçer. Komşu piksellerin birbirine
    yakın olduğunu bilmez; bu yüzden CNN'in ne kadar fark yarattığını göstermek için iyi bir alt sınırdır.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, side: int = 28, hidden: tuple[int, ...] = (512, 256),
                 dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = [nn.AdaptiveAvgPool2d(side), nn.Flatten()]
        width = 3 * side * side
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """[Conv3×3 → BatchNorm → ReLU] × 2 → MaxPool.

    - Conv3×3: 3×3'lük küçük pencerelerle yerel desenleri (kenar, granül, çekirdek sınırı) arar.
    - BatchNorm: her katmanın çıktısını ölçekler; eğitimi hızlandırır ve kararlı yapar.
    - ReLU: negatifleri sıfırlar; ağa doğrusal olmayan ilişkileri öğrenme gücü verir.
    - MaxPool 2×2: görüntüyü yarıya küçültür; sonraki katmanlar daha geniş bir alanı "görür".
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class StudentCNN(nn.Module):
    """Öğrenci: 4 evrişim bloğu + global ortalama havuzlama + sınıflandırıcı (≈0,58 M parametre).

    Boyutların akışı (128×128 girdi için):
        3×128×128 → blok1 → 32×64×64 → blok2 → 64×32×32 → blok3 → 128×16×16 → blok4 → 128×8×8
        → GAP → 128 → Dropout → Linear → 8 sınıf skoru (logit)

    `blocks[-1]` son evrişim bloğudur; Grad-CAM bu katmanın çıktısına uygulanacak.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, channels: tuple[int, ...] = (32, 64, 128, 128),
                 dropout: float = 0.3, width: float = 1.0):
        super().__init__()
        # width < 1 tüm kanal sayılarını küçültür (0,5× → ≈4 kat, 0,25× → ≈16 kat daha az parametre).
        channels = tuple(max(4, round(c * width)) for c in channels)
        blocks, c_in = [], 3
        for c_out in channels:
            blocks.append(conv_block(c_in, c_out))
            c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)      # her kanalın 8×8 haritasının ortalaması → tek sayı
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.blocks(x)))


MODELS = {"mlp": MLP, "student": StudentCNN}


def build_model(name: str, width: float = 1.0) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"model {list(MODELS)} içinden biri olmalı, verilen: {name}")
    return StudentCNN(width=width) if name == "student" else MODELS[name]()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    """Ağırlıkların float32 olarak diskte kaplayacağı yer (MB)."""
    return sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()]) / 2**20
