"""Modeller: MLP (alt sınır), öğrenci CNN (kendi tasarımımız) ve öğretmen ResNet-50.

Her model ham uint8 görüntü (0–255) alır ve ilk katmanında kendi istatistikleriyle normalize eder.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from src.data import NORM_STATS, NUM_CLASSES


class Normalize(nn.Module):
    """uint8 (0–255) → float (0–1) → (x − ortalama) / std. Modelin ilk katmanı.

    Ortalama ve std `buffer` olarak saklanır: eğitilmezler ama modelle birlikte kaydedilir ve GPU'ya taşınır.
    """

    def __init__(self, stats: str):
        super().__init__()
        mean, std = NORM_STATS[stats]
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        return (x - self.mean) / self.std


class MLP(nn.Module):
    """En basit karşılaştırma modeli: uzamsal yapıyı hiç kullanmaz.

    Görüntü 28×28'e küçültülür, düz bir vektöre açılır (3·28·28 = 2352) ve tam bağlantılı katmanlardan geçer.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, side: int = 28, hidden: tuple[int, ...] = (512, 256),
                 dropout: float = 0.3):
        super().__init__()
        self.norm = Normalize("bloodmnist")
        layers: list[nn.Module] = [nn.AdaptiveAvgPool2d(side), nn.Flatten()]
        width = 3 * side * side
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """[Conv3×3 → BatchNorm → ReLU] × 2 → MaxPool 2×2."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class StudentCNN(nn.Module):
    """Öğrenci: Normalize → 4 evrişim bloğu → global ortalama havuzlama → sınıflandırıcı.

    3×128×128 → 32×64×64 → 64×32×32 → 128×16×16 → 128×8×8 → GAP → 128 → Dropout → 8 logit
    `width` tüm kanal sayılarını ölçekler (0,5× ≈ 4 kat, 0,25× ≈ 16 kat daha az parametre).
    `blocks[-1]` son evrişim bloğudur; Grad-CAM buna uygulanacak.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, channels: tuple[int, ...] = (32, 64, 128, 128),
                 dropout: float = 0.3, width: float = 1.0):
        super().__init__()
        self.norm = Normalize("bloodmnist")
        channels = tuple(max(4, round(c * width)) for c in channels)
        blocks, c_in = [], 3
        for c_out in channels:
            blocks.append(conv_block(c_in, c_out))
            c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.blocks(self.norm(x))))


# Dondurma seçenekleri: hangi alt modüller eğitilmeyecek?
#   none   : hiçbiri (tam ince ayar, gövdeye küçük öğrenme oranı)
#   layer4 : kök + layer1–3 donuk; yalnızca layer4 ve sınıflandırıcı eğitilir
#   head   : bütün gövde donuk; yalnızca sınıflandırıcı eğitilir
FREEZE_OPTIONS = {
    "none": (),
    "layer4": ("conv1", "bn1", "layer1", "layer2", "layer3"),
    "head": ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"),
}


class TeacherResNet50(nn.Module):
    """Öğretmen: ImageNet ön eğitimli ResNet-50, son katmanı 8 sınıfa değiştirilmiş (≈23,5 M parametre).

    Dondurulan katmanların BatchNorm'ları `train()` çağrılsa bile eval modunda kalır: hareketli
    ortalama/varyans (running stats) güncellenmez. Aksi halde katman "donuk" olsa bile istatistikleri
    yeni veriye kayar ve ImageNet'te öğrenilmiş davranış sessizce bozulur.
    `net.layer4` son evrişim evresidir; Grad-CAM buna uygulanacak.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True, freeze: str = "none",
                 input_size: int = 0):
        super().__init__()
        if freeze not in FREEZE_OPTIONS:
            raise ValueError(f"freeze {list(FREEZE_OPTIONS)} içinden biri olmalı, verilen: {freeze}")
        # input_size > 0: görüntü ağa girmeden bu boyuta büyütülür (ResNet-50 224 piksel için tasarlandı;
        # 128 pikselde son özellik haritası yalnızca 4×4). 0 = olduğu gibi (128).
        self.input_size = input_size
        self.norm = Normalize("imagenet")
        self.net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)   # 1000 ImageNet sınıfı → 8 hücre sınıfı
        self.frozen = nn.ModuleList(getattr(self.net, name) for name in FREEZE_OPTIONS[freeze])
        for p in self.frozen.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "TeacherResNet50":
        super().train(mode)
        self.frozen.eval()      # donuk katmanlar (ve BatchNorm'ları) her zaman eval modunda
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        if self.input_size and x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False, antialias=False)
        return self.net(x)

    def param_groups(self, lr_backbone: float, lr_head: float) -> list[dict]:
        """Gövdeye küçük, yeni sınıflandırıcıya büyük öğrenme oranı.

        Gövde ImageNet'te zaten iyi özellikler öğrendi; büyük adımlar bu bilgiyi bozar. Sınıflandırıcı ise
        rastgele başlatıldı ve hızlı öğrenmesi gerekiyor.
        """
        head = list(self.net.fc.parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in self.parameters() if p.requires_grad and id(p) not in head_ids]
        groups = [{"params": head, "lr": lr_head, "name": "head"}]
        if backbone:
            groups.insert(0, {"params": backbone, "lr": lr_backbone, "name": "backbone"})
        return groups


def build_model(name: str, width: float = 1.0, freeze: str = "none", pretrained: bool = True,
                input_size: int = 0) -> nn.Module:
    if name == "student":
        return StudentCNN(width=width)
    if name == "mlp":
        return MLP()
    if name == "teacher":
        return TeacherResNet50(freeze=freeze, pretrained=pretrained, input_size=input_size)
    raise ValueError(f"model mlp/student/teacher olmalı, verilen: {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    """Ağırlıkların float32 olarak diskte kaplayacağı yer (MB)."""
    return sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()]) / 2**20
