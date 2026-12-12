"""Eğitim döngüsü (elle yazıldı), SABİT ADIM protokolü.

Kullanım:
    python -m src.train --model student --seed 0
    python -m src.train --model student --width 0.25 --train-fraction 0.01 --seed 3
    python -m src.train --model teacher --seed 0                     # ImageNet ön eğitimli ResNet-50 ince ayarı

Protokol:
    - Her eğitim, veri oranından bağımsız olarak `total_steps` (varsayılan 5.640) güncelleme yapar.
    - Kosinüs öğrenme oranı planı ADIM başına güncellenir; son adımda sıfıra iner.
    - Erken durdurma yok; raporlanan model SON adımdaki modeldir. Doğrulama skoru dalgalı olduğu için
      "en iyi epoch'u seçmek" iyimser yanlılık getirir (bkz. results/archive/v1_epoch_protokolu).
    - Doğrulama her `eval_every` adımda bir (≈ tam verideki bir epoch) ölçülür → öğrenme eğrisi.
    - Test kümesine burada HİÇ bakılmaz.

Çıktılar:
    checkpoints/<run>.pt      son adımın ağırlıkları
    results/runs/<run>.json   ayarlar, öğrenme eğrisi, son doğrulama metrikleri (sınıf bazında F1,
                              karmaşıklık matrisi dahil), parametre, boyut, tahmin süresi, eğitim süresi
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
from torch import nn

from src.data import DEFAULT_TOTAL_STEPS, STEPS_PER_FULL_EPOCH, make_loaders
from src.distill import DistillationLoss, load_teacher
from src.metrics import classification_metrics, detailed_metrics, predict, speed_report
from src.models import build_model, count_params, model_size_mb

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR, RUNS_DIR = ROOT / "checkpoints", ROOT / "results" / "runs"

# Kayıp fonksiyonu imzası: (logit'ler, gerçek etiketler, ham girdi görüntüleri) → skaler kayıp.
# Girdi görüntüleri de verilir çünkü damıtma kaybı öğretmeni AYNI artırılmış görüntülerle çalıştıracak.
LossFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Config:
    model: str = "student"            # mlp | student | teacher
    seed: int = 0
    total_steps: int = DEFAULT_TOTAL_STEPS
    eval_every: int = STEPS_PER_FULL_EPOCH
    lr: float = 1e-3                  # öğrenci/MLP için tek oran; öğretmende yeni sınıflandırıcı katmanın oranı
    lr_backbone: float = 1e-4         # yalnızca öğretmen: ön eğitimli gövdenin oranı
    weight_decay: float = 1e-4
    batch_size: int = 128
    augment: bool = True
    train_fraction: float = 1.0
    width: float = 1.0                # öğrenci genişlik çarpanı
    freeze: str = "none"              # öğretmen dondurma: none | layer4 | head
    pretrained: bool = True           # öğretmen: ImageNet ağırlıkları mı, rastgele mi
    input_size: int = 0               # öğretmen: >0 ise görüntü bu boyuta büyütülür (ek deney: 224)
    kd_teacher: str = ""              # damıtma: "" yok | "same" aynı alt kümeyle eğitilmiş öğretmen (Seçenek B)
                                      #          | "full" tam veriyle eğitilmiş öğretmen (Seçenek A)
    kd_temperature: float = 4.0
    kd_alpha: float = 0.9
    tag: str = ""

    @property
    def run_name(self) -> str:
        parts = [self.model]
        if self.model == "student" and self.width != 1:
            parts.append(f"w{self.width:g}")
        if self.kd_teacher:
            parts.append(f"kd{'-full' if self.kd_teacher == 'full' else ''}"
                         f"-T{self.kd_temperature:g}-a{self.kd_alpha:g}")
        if self.model == "teacher":
            parts += [f"fz-{self.freeze}" if self.freeze != "none" else "", "scratch" if not self.pretrained else "",
                      f"in{self.input_size}" if self.input_size else ""]
        parts += [self.tag, f"frac{self.train_fraction:g}" if self.train_fraction < 1 else "",
                  "noaug" if not self.augment else "", f"s{self.seed}"]
        return "_".join(p for p in parts if p)


def teacher_checkpoint(cfg: Config) -> tuple[str, Path]:
    """Damıtmada kullanılacak öğretmenin eğitim adı ve ağırlık dosyası.

    same (Seçenek B, ana deney): öğrenciyle aynı oran ve tohum → AYNI etiketli alt kümeyle eğitilmiş öğretmen.
    full (Seçenek A, ek deney): tam veriyle eğitilmiş öğretmen (teacher_s0); öğrencinin görmediği etiketleri görmüştür.
    """
    if cfg.kd_teacher == "same":
        name = Config(model="teacher", train_fraction=cfg.train_fraction, seed=cfg.seed).run_name
    elif cfg.kd_teacher == "full":
        name = Config(model="teacher", seed=0).run_name
    else:
        raise ValueError(f"kd_teacher same/full olmalı, verilen: {cfg.kd_teacher!r}")
    return name, CKPT_DIR / f"{name}.pt"


def set_seed(seed: int) -> None:
    """Python, NumPy ve PyTorch'un rastgele sayı üreteçlerini sabitler (tekrarlanabilirlik)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor, _images: torch.Tensor) -> torch.Tensor:
    """Standart çapraz entropi: doğru sınıfa verilen olasılığın negatif logaritması."""
    return F.cross_entropy(logits, targets)


def train_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor, optimizer: torch.optim.Optimizer,
               loss_fn: LossFn) -> float:
    """Tek bir güncelleme adımı. Model önceden `train()` modunda olmalı."""
    # 1) İleri geçiş. bfloat16 karışık hassasiyet: ekran kartında ~2 kat hız, doğruluğa etkisi ihmal edilebilir.
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
        logits = model(x)
    # 2) Kayıp (float32'de hesaplanır).
    loss = loss_fn(logits.float(), y, x)
    # 3) Geri yayılım. Önce eski gradyanlar silinir, yoksa üst üste birikir.
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # 4) Güncelleme: her ağırlık kaybı azaltacak yönde küçük bir adım atar.
    optimizer.step()
    return loss.item()


def make_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """AdamW. Öğretmende iki grup: gövdeye küçük, yeni sınıflandırıcıya büyük öğrenme oranı."""
    if hasattr(model, "param_groups"):
        groups = model.param_groups(lr_backbone=cfg.lr_backbone, lr_head=cfg.lr)
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.lr}]
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def fit(cfg: Config, model: nn.Module | None = None, loss_fn: LossFn = cross_entropy_loss,
        loaders: dict | None = None, verbose: bool = True, save: bool = True) -> dict:
    """Modeli `total_steps` adım eğitir, son modeli kaydeder, sonuç sözlüğünü döndürür."""
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = loaders or make_loaders(batch_size=cfg.batch_size, augment=cfg.augment,
                                      train_fraction=cfg.train_fraction, seed=cfg.seed, total_steps=cfg.total_steps)
    model = (model or build_model(cfg.model, width=cfg.width, freeze=cfg.freeze, pretrained=cfg.pretrained,
                                  input_size=cfg.input_size))
    model = model.to(device, memory_format=torch.channels_last)   # evrişimler bu bellek düzeninde daha hızlı
    teacher_run = None
    if cfg.kd_teacher and loss_fn is cross_entropy_loss:
        teacher_run, ckpt = teacher_checkpoint(cfg)
        loss_fn = DistillationLoss(load_teacher(ckpt, device), cfg.kd_temperature, cfg.kd_alpha)
    optimizer = make_optimizer(model, cfg)
    # Kosinüs planı ADIM başına: öğrenme oranı başta yüksek, son adımda sıfır.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.total_steps)

    history, running, start, t_eval = [], [], time.time(), time.time()
    model.train()
    for step, (x, y) in enumerate(loaders["train"], start=1):
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        running.append(train_step(model, x, y, optimizer, loss_fn))
        scheduler.step()

        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            val = classification_metrics(*predict(model, loaders["val"], device))
            history.append({"step": step, "train_loss": round(float(np.mean(running)), 5),
                            "lr": optimizer.param_groups[-1]["lr"], "sec": round(time.time() - t_eval, 1),
                            **{f"val_{k}": round(v, 5) for k, v in val.items()}})
            if verbose:
                print(f"[{cfg.run_name}] adım {step:5d}/{cfg.total_steps}  eğitim kaybı {history[-1]['train_loss']:.4f}  "
                      f"doğr. kaybı {val['loss']:.4f}  doğr. makro-F1 {val['macro_f1']:.4f}  {history[-1]['sec']} sn",
                      flush=True)
            running, t_eval = [], time.time()
            model.train()
    if step != cfg.total_steps:
        raise RuntimeError(f"eğitim yükleyicisi {cfg.total_steps} yerine {step} adım verdi")

    train_minutes = round((time.time() - start) / 60, 2)
    logits, y = predict(model, loaders["val"], device)
    result = {
        "run": cfg.run_name, "config": asdict(cfg), "teacher_run": teacher_run,
        "train_size": len(loaders["train"].dataset), "val_size": len(loaders["val"].dataset),
        "final_val": {**classification_metrics(logits, y), **detailed_metrics(logits, y)},
        # son 5 değerlendirmenin ortalaması: tek bir noktaya bağlı olmayan, daha kararlı özet
        "last5_val_macro_f1": round(float(np.mean([r["val_macro_f1"] for r in history[-5:]])), 5),
        "params": count_params(model), "size_mb": round(model_size_mb(model), 3),
        "train_minutes": train_minutes,
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None,
        "history": history,
        "env": {"torch": torch.__version__, "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
    }
    if save:
        CKPT_DIR.mkdir(exist_ok=True)
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT_DIR / f"{cfg.run_name}.pt")
        result["speed"] = speed_report(model)
        (RUNS_DIR / f"{cfg.run_name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    return result


def load_trained(run: str, device: torch.device) -> nn.Module:
    """Bitmiş bir eğitimin son modelini (eval modunda) yükler; ayarları results/runs/<run>.json'dan okur."""
    cfg = json.loads((RUNS_DIR / f"{run}.json").read_text(encoding="utf-8"))["config"]
    model = build_model(cfg["model"], width=cfg.get("width", 1.0), freeze=cfg.get("freeze", "none"),
                        pretrained=False, input_size=cfg.get("input_size", 0))
    model.load_state_dict(torch.load(CKPT_DIR / f"{run}.pt", map_location="cpu", weights_only=True))
    return model.to(device, memory_format=torch.channels_last).eval()


def parse_config(argv: list[str] | None = None) -> Config:
    p = argparse.ArgumentParser(description="Modeli çapraz entropiyle eğitir (damıtmasız).")
    p.add_argument("--model", default="student", choices=["mlp", "student", "teacher"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=DEFAULT_TOTAL_STEPS)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--freeze", default="none", choices=["none", "layer4", "head"])
    p.add_argument("--scratch", action="store_true", help="öğretmeni ImageNet ağırlıkları olmadan başlat")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--input-size", type=int, default=0, help="öğretmen: görüntüyü bu boyuta büyüt (örn. 224)")
    p.add_argument("--kd-teacher", default="", choices=["", "same", "full"], help="damıtma öğretmeni")
    p.add_argument("--kd-temperature", type=float, default=4.0)
    p.add_argument("--kd-alpha", type=float, default=0.9)
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    if a.kd_teacher and a.model == "teacher":
        p.error("damıtma yalnızca öğrenci/MLP için")
    return Config(model=a.model, seed=a.seed, total_steps=a.total_steps, lr=a.lr, lr_backbone=a.lr_backbone,
                  batch_size=a.batch_size, train_fraction=a.train_fraction, width=a.width, freeze=a.freeze,
                  pretrained=not a.scratch, augment=not a.no_augment, input_size=a.input_size,
                  kd_teacher=a.kd_teacher, kd_temperature=a.kd_temperature, kd_alpha=a.kd_alpha, tag=a.tag)


def main() -> None:
    r = fit(parse_config())
    v = r["final_val"]
    print(f"\nSon doğrulama: makro-F1 {v['macro_f1']:.4f}  doğruluk {v['acc']:.4f}  "
          f"(son 5 ort. {r['last5_val_macro_f1']:.4f})  |  {r['params']:,} parametre, {r['size_mb']} MB, "
          f"{r['train_minutes']} dk, tepe GPU belleği {r['peak_gpu_mb']} MB  |  hız {r['speed']}")


if __name__ == "__main__":
    main()
