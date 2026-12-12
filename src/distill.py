"""Bilgi damıtma (Hinton vd., 2015): öğrenci, öğretmenin yumuşak olasılıklarını taklit eder.

    L = α · T² · KL( softmax(z_öğretmen / T) ‖ softmax(z_öğrenci / T) ) + (1 − α) · CE(z_öğrenci, y)

- T (sıcaklık): logit'ler T'ye bölünür. T büyüdükçe dağılım yumuşar; öğretmenin "yanlış" sınıflara
  verdiği küçük olasılıklar (örn. "bu immatür granülosit biraz monosite benziyor") görünür hale gelir.
  Bu bilgiye "karanlık bilgi" denir; tek-sıcak (one-hot) etikette yoktur.
- T² çarpanı: yumuşatılmış dağılımda gradyanlar 1/T² kadar küçülür; T² ile çarpmak iki terimin
  ağırlığını T'den bağımsız tutar.
- α: öğretmeni taklit etme ile gerçek etiketi öğrenme arasındaki denge.

Öğretmen dondurulmuştur (eval modu, gradyan yok) ve öğrenciyle AYNI artırılmış batch'i görür.
Her model kendi normalizasyonunu içinde yaptığı için aynı ham uint8 görüntü ikisine de verilebilir.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.models import TeacherResNet50


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor,
            temperature: float, alpha: float) -> torch.Tensor:
    """Damıtma kaybı. α=0 → yalnızca çapraz entropi; α=1 → yalnızca öğretmeni taklit."""
    if temperature <= 0:
        raise ValueError(f"sıcaklık pozitif olmalı, verilen: {temperature}")
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha 0 ile 1 arasında olmalı, verilen: {alpha}")
    t = temperature
    # KL(p_öğretmen ‖ p_öğrenci). log_target=True: iki taraf da log-olasılık → sayısal olarak kararlı.
    soft = F.kl_div(F.log_softmax(student_logits / t, dim=1), F.log_softmax(teacher_logits / t, dim=1),
                    reduction="batchmean", log_target=True) * t * t
    hard = F.cross_entropy(student_logits, targets)
    return alpha * soft + (1 - alpha) * hard


def load_teacher(checkpoint: Path, device: torch.device, input_size: int = 0) -> nn.Module:
    """Eğitilmiş öğretmeni yükler ve dondurur."""
    if not checkpoint.exists():
        raise FileNotFoundError(f"öğretmen ağırlıkları yok: {checkpoint}. Önce öğretmen ızgarasını çalıştırın.")
    teacher = TeacherResNet50(pretrained=False, input_size=input_size)
    teacher.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    teacher = teacher.to(device, memory_format=torch.channels_last).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


class DistillationLoss:
    """`fit`'e verilen kayıp fonksiyonu: (öğrenci logit'leri, etiketler, ham görüntüler) → kayıp."""

    def __init__(self, teacher: nn.Module, temperature: float, alpha: float):
        self.teacher, self.temperature, self.alpha = teacher.eval(), temperature, alpha

    @torch.no_grad()
    def teacher_logits(self, images: torch.Tensor) -> torch.Tensor:
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.device.type == "cuda"):
            return self.teacher(images).float()

    def __call__(self, logits: torch.Tensor, targets: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        return kd_loss(logits, self.teacher_logits(images), targets, self.temperature, self.alpha)
