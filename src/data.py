"""Veri hattı: BloodMNIST'i yükler, kopyaları ayıklar, normalize eder, artırır ve batch'ler.

Tüm deneyler veriyi bu dosyadaki `make_loaders` fonksiyonuyla alır. Böylece her model
aynı ön işlemeyi görür ve karşılaştırmalar adil olur.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "bloodmnist_128.npz"
SPLITS = ("train", "val", "test")
CLASSES = ("bazofil", "eozinofil", "eritroblast", "immatür granülosit",
           "lenfosit", "monosit", "nötrofil", "trombosit")
NUM_CLASSES = len(CLASSES)

# Normalizasyon istatistikleri (R, G, B).
# Öğrenci: yalnızca eğitim kümesinden hesaplandı (notebooks/01_veri_inceleme.ipynb, bölüm 4).
# Öğretmen: ImageNet değerleri, çünkü ön eğitimli ağırlıklar bu ölçekle eğitildi.
NORM_STATS = {
    "bloodmnist": ((0.7960, 0.6596, 0.6964), (0.2258, 0.2586, 0.0957)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


# --------------------------------------------------------------------------- yükleme
def load_arrays(path: Path = DATA_FILE) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """.npz dosyasından her küme için (görüntüler, etiketler) döndürür.

    Görüntüler: (N, 128, 128, 3) uint8, etiketler: (N,) int64.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce notebooks/01_veri_inceleme.ipynb ile veriyi indirin.")
    raw = np.load(path)
    return {s: (raw[f"{s}_images"], raw[f"{s}_labels"].ravel().astype(np.int64)) for s in SPLITS}


def find_leaked_indices(arrays: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    """Daha önceki bir kümede birebir aynısı bulunan doğrulama/test örneklerinin indeksleri.

    Sıra train → val → test: doğrulamadaki bir görüntü eğitimde varsa çıkarılır; testteki bir
    görüntü eğitimde veya doğrulamada varsa çıkarılır. Eğitim kümesine dokunulmaz.
    """
    seen: set[str] = set()
    leaked: dict[str, np.ndarray] = {}
    for split in SPLITS:
        hashes = [hashlib.md5(img.tobytes()).hexdigest() for img in arrays[split][0]]
        leaked[split] = np.array([i for i, h in enumerate(hashes) if h in seen], dtype=np.int64)
        seen.update(hashes)
    leaked["train"] = np.array([], dtype=np.int64)
    return leaked


def stratified_fraction(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Her sınıftan aynı oranda örnek seçer (D4 az veri deneyi için). İndeksleri döndürür."""
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction 0 ile 1 arasında olmalı, verilen: {fraction}")
    if fraction == 1:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    picked = [rng.choice(np.where(labels == c)[0], max(1, round(fraction * (labels == c).sum())), replace=False)
              for c in np.unique(labels)]
    return np.sort(np.concatenate(picked))


# --------------------------------------------------------------------------- dönüşümler
class RandomRot90:
    """Görüntüyü rastgele 0°, 90°, 180° veya 270° döndürür. Hücrelerin yönü olmadığı için güvenli."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(-2, -1))


def build_transform(norm: str, augment: bool) -> T.Compose:
    """uint8 (3,H,W) tensörü → normalize edilmiş float tensör. Artırma yalnızca eğitimde açılır."""
    if norm not in NORM_STATS:
        raise ValueError(f"norm {list(NORM_STATS)} içinden biri olmalı, verilen: {norm}")
    mean, std = NORM_STATS[norm]
    steps = []
    if augment:
        steps += [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            RandomRot90(),
            # Boyama yoğunluğu laboratuvardan laboratuvara değişir; hafif renk oynaması buna karşı dayanıklılık kazandırır.
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        ]
    steps += [T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]  # 0–255 → 0–1 → (x − ort.) / std
    return T.Compose(steps)


# --------------------------------------------------------------------------- Dataset
class BloodDataset(Dataset):
    """Bellekteki NumPy dizisini PyTorch'un istediği (görüntü, etiket) çiftlerine çevirir."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform: T.Compose):
        if len(images) != len(labels):
            raise ValueError("görüntü ve etiket sayısı eşit değil")
        # (N, H, W, 3) → (N, 3, H, W): PyTorch kanalları öne alır.
        self.images = torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2)))
        self.labels = torch.from_numpy(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform(self.images[i]), self.labels[i]


# --------------------------------------------------------------------------- DataLoader
def make_loaders(norm: str = "bloodmnist", batch_size: int = 128, augment: bool = True,
                 train_fraction: float = 1.0, seed: int = 0, num_workers: int = 4,
                 arrays: dict | None = None) -> dict[str, DataLoader]:
    """Eğitim, doğrulama ve test için DataLoader'lar.

    norm:           "bloodmnist" (öğrenci, MLP) veya "imagenet" (ön eğitimli ResNet-50)
    augment:        eğitimde veri artırma (D5 deneyinde kapatılır)
    train_fraction: eğitim verisinin kullanılacak oranı (D4 deneyi: 0.1, 0.25, 1.0)
    seed:           karıştırma sırası ve alt küme seçimi için tohum
    num_workers:    veriyi paralel hazırlayan işlemci süreci sayısı. 4 işçi bir eğitim turunu
                    47 sn'den 13 sn'ye indirdi. Windows'ta >0 ise çağıran betik
                    `if __name__ == "__main__":` bloğu içinde çalışmalıdır.
    """
    arrays = arrays or load_arrays()
    leaked = find_leaked_indices(arrays)
    loaders = {}
    for split in SPLITS:
        images, labels = arrays[split]
        keep = np.setdiff1d(np.arange(len(labels)), leaked[split])
        if split == "train":
            keep = stratified_fraction(labels, train_fraction, seed)
        is_train = split == "train"
        ds = BloodDataset(images[keep], labels[keep], build_transform(norm, augment and is_train))
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=is_train, num_workers=num_workers,
            pin_memory=torch.cuda.is_available(), drop_last=False,
            persistent_workers=num_workers > 0,   # işçiler her epoch'ta yeniden açılmasın
            generator=torch.Generator().manual_seed(seed) if is_train else None,
        )
    return loaders
