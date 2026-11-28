"""Veri hattı: BloodMNIST'i yükler, kopyaları ayıklar, artırır ve batch'ler.

Hat HAM görüntü (uint8, 0–255) verir; normalizasyon her modelin ilk katmanındadır (src/models.py,
`Normalize`). Böylece damıtmada aynı artırılmış görüntü hem öğretmene (ImageNet istatistikleri) hem
öğrenciye (kendi istatistiklerimiz) verilebilir: artırma bir kez, normalizasyon iki ayrı şekilde.

Eğitim yükleyicisi epoch değil SABİT ADIM sayısı kadar batch üretir (`CycleSampler`). Böylece %1 ile
%100 veri oranında model aynı sayıda güncelleme alır; "az veri" etkisi "az eğitim" etkisiyle karışmaz.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import v2 as T

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "bloodmnist_128.npz"
SPLITS = ("train", "val", "test")
CLASSES = ("bazofil", "eozinofil", "eritroblast", "immatür granülosit",
           "lenfosit", "monosit", "nötrofil", "trombosit")
NUM_CLASSES = len(CLASSES)

# Tam veride 60 epoch ≈ 94 batch × 60 = 5.640 güncelleme. Bütün veri oranlarında bu sabit tutulur.
STEPS_PER_FULL_EPOCH = 94
DEFAULT_TOTAL_STEPS = STEPS_PER_FULL_EPOCH * 60

# Normalizasyon istatistikleri (R, G, B), modellerin içindeki `Normalize` katmanı kullanır.
# Öğrenci: yalnızca eğitim kümesinden hesaplandı (notebooks/01_veri_inceleme.ipynb, bölüm 4).
# Öğretmen: ImageNet değerleri, çünkü ön eğitimli ağırlıklar bu ölçekle eğitildi.
NORM_STATS = {
    "bloodmnist": ((0.7960, 0.6596, 0.6964), (0.2258, 0.2586, 0.0957)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


# --------------------------------------------------------------------------- yükleme
def load_arrays(path: Path = DATA_FILE) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """.npz dosyasından her küme için (görüntüler (N,128,128,3) uint8, etiketler (N,) int64)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce notebooks/01_veri_inceleme.ipynb ile veriyi indirin.")
    raw = np.load(path)
    return {s: (raw[f"{s}_images"], raw[f"{s}_labels"].ravel().astype(np.int64)) for s in SPLITS}


def find_leaked_indices(arrays: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    """Daha önceki bir kümede birebir aynısı bulunan doğrulama/test örneklerinin indeksleri.

    Sıra train → val → test. Eğitim kümesine dokunulmaz.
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
    """Her sınıftan aynı oranda örnek seçer. Aynı (fraction, seed) → aynı alt küme.

    Öğretmen ve öğrenci aynı oran ve tohumla çağrıldığında AYNI etiketli görüntüleri görür.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction 0 ile 1 arasında olmalı, verilen: {fraction}")
    if fraction == 1:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    picked = [rng.choice(np.where(labels == c)[0], max(1, round(fraction * (labels == c).sum())), replace=False)
              for c in np.unique(labels)]
    return np.sort(np.concatenate(picked))


# --------------------------------------------------------------------------- artırma
class RandomRot90:
    """Görüntüyü rastgele 0°, 90°, 180° veya 270° döndürür. Hücrelerin yönü olmadığı için güvenli."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(-2, -1))


def build_augment() -> T.Compose:
    """Yalnızca eğitimde uygulanan artırmalar. Girdi ve çıktı uint8 (3,H,W)."""
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        RandomRot90(),
        # Boyama yoğunluğu laboratuvardan laboratuvara değişir; hafif renk oynaması buna karşı dayanıklılık kazandırır.
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
    ])


# --------------------------------------------------------------------------- Dataset ve örnekleyici
class BloodDataset(Dataset):
    """(görüntü uint8 (3,H,W), etiket) çiftleri. Normalizasyon YAPMAZ."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: T.Compose | None = None):
        if len(images) != len(labels):
            raise ValueError("görüntü ve etiket sayısı eşit değil")
        # (N, H, W, 3) → (N, 3, H, W): PyTorch kanalları öne alır.
        self.images = torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2)))
        self.labels = torch.from_numpy(labels)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.images[i]
        return (self.augment(x) if self.augment else x), self.labels[i]


class CycleSampler(Sampler[int]):
    """Veriyi art arda karıştırılmış turlarla dolaşır ve toplam `num_samples` indeks üretir.

    Her turda her örnek tam bir kez görülür (yerine koymadan örnekleme); tur bitince yeni bir
    karıştırma başlar. Böylece yükleyici, veri ne kadar küçük olursa olsun tam olarak istenen
    adım sayısı kadar batch verir.
    """

    def __init__(self, n: int, num_samples: int, seed: int):
        self.n, self.num_samples, self.seed = n, num_samples, seed

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator().manual_seed(self.seed)
        produced = 0
        while produced < self.num_samples:
            perm = torch.randperm(self.n, generator=g)[: self.num_samples - produced].tolist()
            yield from perm
            produced += len(perm)

    def __len__(self) -> int:
        return self.num_samples


# --------------------------------------------------------------------------- DataLoader
def make_loaders(batch_size: int = 128, augment: bool = True, train_fraction: float = 1.0, seed: int = 0,
                 total_steps: int = DEFAULT_TOTAL_STEPS, num_workers: int = 4,
                 arrays: dict | None = None) -> dict[str, DataLoader]:
    """Eğitim, doğrulama ve test için DataLoader'lar. Hepsi ham uint8 görüntü verir.

    augment:        eğitimde veri artırma (D5 deneyinde kapatılır)
    train_fraction: eğitim verisinin kullanılacak oranı (0.01, 0.05, 0.1, 0.25, 1.0)
    seed:           alt küme seçimi ve karıştırma sırası için tohum
    total_steps:    eğitim yükleyicisinin üreteceği batch sayısı (= güncelleme adımı)
    num_workers:    veriyi paralel hazırlayan süreç sayısı. Windows'ta >0 ise çağıran betik
                    `if __name__ == "__main__":` bloğu içinde çalışmalıdır.
    """
    arrays = arrays or load_arrays()
    leaked = find_leaked_indices(arrays)
    loaders = {}
    for split in SPLITS:
        images, labels = arrays[split]
        if split == "train":
            keep = stratified_fraction(labels, train_fraction, seed)
            ds = BloodDataset(images[keep], labels[keep], build_augment() if augment else None)
            sampler = CycleSampler(len(ds), total_steps * batch_size, seed)
            loaders[split] = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                                        pin_memory=torch.cuda.is_available())
        else:
            keep = np.setdiff1d(np.arange(len(labels)), leaked[split])
            ds = BloodDataset(images[keep], labels[keep])
            loaders[split] = DataLoader(ds, batch_size=256, shuffle=False, num_workers=min(num_workers, 2),
                                        pin_memory=torch.cuda.is_available(),
                                        persistent_workers=num_workers > 0)  # her değerlendirmede yeniden açılmasın
    return loaders
