"""Grad-CAM (Selvaraju vd., 2017), kütüphanesiz uygulama.

Soru: model bir sınıfa karar verirken görüntünün NERESİNE bakıyor?

1. Seçilen evrişim katmanının çıktısı A (K kanal × h × w) ileri geçişte saklanır.
2. Hedef sınıfın skoru y_c'nin A'ya göre gradyanı geri geçişte alınır.
3. Her kanalın önemi = gradyanının uzamsal ortalaması: w_k = ortalama(∂y_c / ∂A_k).
4. Harita = ReLU(Σ_k w_k · A_k): yalnızca sınıfı DESTEKLEYEN bölgeler kalır.
5. Girdi boyutuna (128×128) büyütülür ve her görüntü için [0, 1] aralığına ölçeklenir.

Katmanlar: öğrenci `blocks[-1]` (8×8), öğretmen `net.layer4` (4×4; 224 girdide 7×7).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def target_layer(model: nn.Module) -> nn.Module:
    """Modelin son evrişim evresi."""
    if hasattr(model, "blocks"):
        return model.blocks[-1]
    if hasattr(model, "net") and hasattr(model.net, "layer4"):
        return model.net.layer4
    raise ValueError(f"{type(model).__name__} için Grad-CAM katmanı tanımlı değil")


def grad_cam(model: nn.Module, images: torch.Tensor, class_idx: torch.Tensor | None = None) -> torch.Tensor:
    """(N, 128, 128) boyutunda, [0, 1] aralığında ısı haritaları. class_idx yoksa modelin kendi tahmini."""
    model.eval()
    store: dict[str, torch.Tensor] = {}

    def hook(_module, _inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer(model).register_forward_hook(hook)
    try:
        # Girdi 0–1 float ve gradyan isteyen tensör: model dondurulmuş olsa bile (öğretmen) gradyan akar.
        x = (images.float() / 255.0).requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            idx = logits.argmax(1) if class_idx is None else class_idx.to(logits.device)
            model.zero_grad(set_to_none=True)
            logits.gather(1, idx.view(-1, 1)).sum().backward()
    finally:
        handle.remove()

    act, grad = store["act"].detach().float(), store["grad"].float()
    # store → aktivasyon → gradyan kancası → lambda → store döngüsü C++ tarafından geçtiği için çöp toplayıcı
    # onu kıramaz; temizlenmezse her parçanın hesaplama grafiği GPU'da kalır (uzun analizde bellek taşması).
    store.clear()
    del logits, x
    weights = grad.mean(dim=(2, 3), keepdim=True)                 # w_k
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))       # ReLU(Σ w_k A_k)
    cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    peak = cam.flatten(1).max(1).values.clamp_min(1e-8).view(-1, 1, 1)
    return (cam / peak).cpu()


def pearson(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Görüntü başına iki haritanın Pearson korelasyonu (−1…1). Sabit harita → 0."""
    a, b = a.flatten(1).double(), b.flatten(1).double()
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    den = (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)
    return ((a * b).sum(1) / den).numpy()


def otsu_mask(images: torch.Tensor) -> torch.Tensor:
    """Yaklaşık hücre maskesi: gri tonda Otsu eşiğinin altında kalan (boyanmış, koyu) pikseller.

    Veri setinde uzman maskesi olmadığı için kaba bir yaklaşımdır: lökosit/çekirdek ve koyu boyanmış
    bölgeleri yakalar, açık renkli arka planı dışarıda bırakır.
    """
    gray = (0.299 * images[:, 0] + 0.587 * images[:, 1] + 0.114 * images[:, 2]).round().clamp(0, 255).long()
    masks = []
    for g in gray:
        hist = torch.bincount(g.flatten(), minlength=256).double()
        p = hist / hist.sum()
        w0, mu = torch.cumsum(p, 0), torch.cumsum(p * torch.arange(256, dtype=torch.double), 0)
        between = (mu[-1] * w0 - mu) ** 2 / (w0 * (1 - w0)).clamp_min(1e-12)   # sınıflar arası varyans
        masks.append(g <= int(between.argmax()))
    return torch.stack(masks)


def energy_in_mask(cam: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Isı haritası toplamının maske içinde kalan oranı. Rastgele bakış ≈ maskenin alan oranı."""
    return ((cam * mask).flatten(1).sum(1) / cam.flatten(1).sum(1).clamp_min(1e-12)).double().numpy()


def top_iou(a: torch.Tensor, b: torch.Tensor, q: float = 0.8) -> np.ndarray:
    """Her haritanın en sıcak %20'lik bölgesinin kesişim/birleşim oranı (0…1)."""
    a, b = a.flatten(1), b.flatten(1)
    ma = a >= torch.quantile(a.float(), q, dim=1, keepdim=True)
    mb = b >= torch.quantile(b.float(), q, dim=1, keepdim=True)
    inter, union = (ma & mb).sum(1).double(), (ma | mb).sum(1).double().clamp_min(1)
    return (inter / union).numpy()
