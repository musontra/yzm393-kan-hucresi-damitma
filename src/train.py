"""Eğitim döngüsü (elle yazıldı) ve değerlendirme.

Kullanım:
    python -m src.train --model student --seed 0
    python -m src.train --model mlp --seed 0 --epochs 40

Her çalıştırma iki dosya üretir:
    checkpoints/<run>.pt        SON epoch'un ağırlıkları (raporlanan model budur)
    results/runs/<run>.json     ayarlar, epoch geçmişi, son ve en iyi doğrulama metrikleri, ortam bilgisi

Neden son epoch? Kosinüs planı öğrenme oranını sona doğru sıfıra indirir; model orada sakinleşir.
Doğrulama skoru epoch'tan epoch'a çok dalgalandığı için "en iyi epoch'u seçmek" şanslı bir tepeyi
seçmek olur (iyimser yanlılık). İlk denemede erken durdurma da bu dalgalanma yüzünden eğitimi
24. epoch'ta, öğrenme oranı henüz yüksekken kesmişti. Bu yüzden her model sabit sayıda epoch eğitilir.

ÖNEMLİ: Burada test kümesine HİÇ bakılmaz. Test değerlendirmesi tüm ayarlar seçildikten sonra
ayrı bir adımda, bir kez yapılır (veri sızıntısını önlemek için).
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch import nn

from src.data import NUM_CLASSES, make_loaders
from src.models import build_model, count_params, model_size_mb

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR, RUNS_DIR = ROOT / "checkpoints", ROOT / "results" / "runs"

# Kayıp fonksiyonu imzası: (modelin logit'leri, gerçek etiketler, girdi görüntüleri) → skaler kayıp.
# Girdi görüntüleri de verilir çünkü damıtma kaybı öğretmeni aynı görüntülerle çalıştıracak (Adım 4).
LossFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Config:
    model: str = "student"
    seed: int = 0
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    augment: bool = True
    train_fraction: float = 1.0
    norm: str = "bloodmnist"
    width: float = 1.0           # öğrenci genişlik çarpanı (1, 0.5, 0.25)
    tag: str = ""                # deney adına eklenecek açıklama (ör. "d5_noaug")

    @property
    def run_name(self) -> str:
        parts = [self.model, f"w{self.width:g}" if self.model == "student" and self.width != 1 else "", self.tag, f"frac{self.train_fraction:g}" if self.train_fraction < 1 else "",
                 "noaug" if not self.augment else "", f"s{self.seed}"]
        return "_".join(p for p in parts if p)


def set_seed(seed: int) -> None:
    """Python, NumPy ve PyTorch'un rastgele sayı üreteçlerini sabitler (tekrarlanabilirlik)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor, _images: torch.Tensor) -> torch.Tensor:
    """Standart çapraz entropi: doğru sınıfa verilen olasılığın negatif logaritması."""
    return F.cross_entropy(logits, targets)


# --------------------------------------------------------------------------- değerlendirme
@torch.no_grad()   # değerlendirmede gradyan gerekmez: bellek ve zaman tasarrufu
def evaluate(model: nn.Module, loader, device: torch.device) -> dict:
    """Bir kümede kayıp ve sınıflandırma metriklerini hesaplar."""
    model.eval()   # Dropout kapanır, BatchNorm eğitimde öğrendiği istatistikleri kullanır
    all_logits, all_y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            all_logits.append(model(x).float().cpu())
        all_y.append(y)
    logits, y = torch.cat(all_logits), torch.cat(all_y)
    probs = logits.softmax(1).numpy()
    pred, yt = probs.argmax(1), y.numpy()
    return {
        "loss": F.cross_entropy(logits, y).item(),
        "acc": float((pred == yt).mean()),
        "balanced_acc": float(balanced_accuracy_score(yt, pred)),
        "macro_f1": float(f1_score(yt, pred, average="macro")),
        "macro_auc": float(roc_auc_score(yt, probs, multi_class="ovr", labels=list(range(NUM_CLASSES)))),
    }


# --------------------------------------------------------------------------- tek epoch
def train_one_epoch(model: nn.Module, loader, optimizer: torch.optim.Optimizer, loss_fn: LossFn,
                    device: torch.device) -> float:
    """Eğitim kümesinin tamamından bir kez geçer. Ortalama eğitim kaybını döndürür."""
    model.train()   # Dropout ve BatchNorm eğitim moduna geçer
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        # 1) İleri geçiş: görüntüler modelden geçer, her sınıf için bir skor (logit) çıkar.
        #    bfloat16 karışık hassasiyet: ekran kartında yaklaşık 2 kat hız, doğruluğa etkisi ihmal edilebilir.
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        # 2) Kayıp: tahminler gerçek etiketlerden ne kadar uzak? (float32'de hesaplanır)
        loss = loss_fn(logits.float(), y, x)

        # 3) Geri yayılım: kaybın her ağırlığa göre türevi (gradyan) hesaplanır.
        optimizer.zero_grad(set_to_none=True)   # önceki batch'in gradyanlarını sil, yoksa üst üste birikir
        loss.backward()
        # 4) Güncelleme: her ağırlık, kaybı azaltacak yönde küçük bir adım atar.
        optimizer.step()

        total += loss.item() * len(y)
        n += len(y)
    return total / n


# --------------------------------------------------------------------------- tam eğitim
def fit(cfg: Config, model: nn.Module | None = None, loss_fn: LossFn = cross_entropy_loss,
        param_groups: list[dict] | None = None, loaders: dict | None = None, verbose: bool = True) -> dict:
    """Modeli eğitir, en iyi epoch'u kaydeder, sonuç sözlüğünü döndürür."""
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = loaders or make_loaders(norm=cfg.norm, batch_size=cfg.batch_size, augment=cfg.augment,
                                      train_fraction=cfg.train_fraction, seed=cfg.seed)
    model = (model or build_model(cfg.model, width=cfg.width)).to(device)

    # AdamW: her ağırlık için uyarlanır adım boyu (Adam) + ayrık ağırlık azaltma (aşırı öğrenmeye karşı).
    optimizer = torch.optim.AdamW(param_groups or model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Kosinüs planı: öğrenme oranı başta yüksek (hızlı ilerle), sona doğru sıfıra iner (ince ayar).
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    CKPT_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CKPT_DIR / f"{cfg.run_name}.pt"
    best_f1, best_epoch, history, start = -1.0, -1, [], time.time()   # en iyi epoch yalnızca bilgi amaçlı

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, loss_fn, device)
        scheduler.step()
        val = evaluate(model, loaders["val"], device)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "lr": optimizer.param_groups[0]["lr"],
                        "sec": round(time.time() - t0, 1), **{f"val_{k}": round(v, 5) for k, v in val.items()}})

        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
        if verbose:
            print(f"[{cfg.run_name}] epoch {epoch:3d}  eğitim kaybı {train_loss:.4f}  doğr. kaybı {val['loss']:.4f}  "
                  f"doğr. makro-F1 {val['macro_f1']:.4f}  {history[-1]['sec']} sn", flush=True)

    torch.save(model.state_dict(), ckpt)   # son epoch
    val_of = lambda row: {k.removeprefix("val_"): v for k, v in row.items() if k.startswith("val_")}
    result = {
        "run": cfg.run_name, "config": asdict(cfg),
        "final_val": val_of(history[-1]),
        # son 5 epoch'un ortalaması: tek bir epoch'a bağlı olmayan, daha kararlı bir özet
        "last5_val_macro_f1": round(float(np.mean([r["val_macro_f1"] for r in history[-5:]])), 5),
        "best_epoch": best_epoch, "best_val": val_of(history[best_epoch - 1]),
        "params": count_params(model), "size_mb": round(model_size_mb(model), 3),
        "train_minutes": round((time.time() - start) / 60, 2), "history": history,
        "env": {"torch": torch.__version__, "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
    }
    (RUNS_DIR / f"{cfg.run_name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Modeli çapraz entropiyle eğitir (damıtmasız).")
    p.add_argument("--model", default="student", choices=["mlp", "student"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    cfg = Config(model=a.model, seed=a.seed, epochs=a.epochs, lr=a.lr, width=a.width,
                 train_fraction=a.train_fraction, augment=not a.no_augment, tag=a.tag)
    r = fit(cfg)
    print(f"\nSon epoch doğrulama: {r['final_val']}\nSon 5 epoch ort. makro-F1: {r['last5_val_macro_f1']}  |  "
          f"{r['params']:,} parametre, {r['size_mb']} MB, {r['train_minutes']} dk")


if __name__ == "__main__":
    main()
