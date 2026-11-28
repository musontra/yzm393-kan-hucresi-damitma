"""Değerlendirme metrikleri ve çıkarım (tahmin) süresi ölçümü."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch import nn

from src.data import NUM_CLASSES


@torch.no_grad()   # değerlendirmede gradyan gerekmez: bellek ve zaman tasarrufu
def predict(model: nn.Module, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Bütün kümenin logit'lerini ve etiketlerini (CPU, float32) döndürür."""
    model.eval()   # Dropout kapanır, BatchNorm eğitimde öğrendiği istatistikleri kullanır
    all_logits, all_y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            all_logits.append(model(x).float().cpu())
        all_y.append(y)
    return torch.cat(all_logits), torch.cat(all_y)


def classification_metrics(logits: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Özet metrikler (her değerlendirmede, öğrenme eğrisi için)."""
    probs = logits.softmax(1).numpy()
    pred, yt = probs.argmax(1), y.numpy()
    return {
        "loss": F.cross_entropy(logits, y).item(),
        "acc": float((pred == yt).mean()),
        "balanced_acc": float(balanced_accuracy_score(yt, pred)),
        "macro_f1": float(f1_score(yt, pred, average="macro")),
        "macro_auc": float(roc_auc_score(yt, probs, multi_class="ovr", labels=list(range(NUM_CLASSES)))),
    }


def detailed_metrics(logits: torch.Tensor, y: torch.Tensor) -> dict[str, list]:
    """Sınıf bazında F1 ve karmaşıklık matrisi (satır = gerçek sınıf, sütun = tahmin)."""
    pred, yt = logits.argmax(1).numpy(), y.numpy()
    labels = list(range(NUM_CLASSES))
    return {
        "per_class_f1": [round(float(v), 5) for v in f1_score(yt, pred, average=None, labels=labels)],
        "confusion_matrix": confusion_matrix(yt, pred, labels=labels).tolist(),
    }


@torch.no_grad()
def inference_ms_per_image(model: nn.Module, device: torch.device, batch_size: int = 1, iters: int = 50,
                           warmup: int = 10, side: int = 128) -> float:
    """Görüntü başına ortalama tahmin süresi (ms). Isınma turları ölçüme dahil edilmez.

    batch_size=1: tek görüntü gecikmesi (gerçek kullanımda bir hücreye anında cevap).
    GPU'da işlem asenkron olduğu için süre ölçmeden önce `synchronize` ile bitmesi beklenir.
    """
    model = model.to(device).eval()
    x = torch.randint(0, 256, (batch_size, 3, side, side), dtype=torch.uint8, device=device)
    x = x.contiguous(memory_format=torch.channels_last)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(x)
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    sync()
    return (time.perf_counter() - t0) / (iters * batch_size) * 1000


def speed_report(model: nn.Module) -> dict[str, float]:
    """CPU ve GPU'da görüntü başına tahmin süresi (float32, gerçek kullanıma yakın)."""
    report = {"cpu_ms_bs1": round(inference_ms_per_image(model, torch.device("cpu"), iters=30), 3),
              "cpu_threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        report["gpu_ms_bs1"] = round(inference_ms_per_image(model, gpu), 3)
        report["gpu_ms_bs128"] = round(inference_ms_per_image(model, gpu, batch_size=128, iters=20), 4)
    return report
