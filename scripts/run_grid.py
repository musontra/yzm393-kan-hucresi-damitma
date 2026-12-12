"""Az veri ızgarasını sırayla çalıştırır. Kaldığı yerden devam eder (sonucu olan eğitimi atlar).

Kullanım:
    python scripts/run_grid.py --model teacher                  # 19 öğretmen eğitimi
    python scripts/run_grid.py --model student --width 0.25     # damıtmasız öğrenci ızgarası
    python scripts/run_grid.py --model teacher --dry-run        # yalnızca listeyi göster

Her eğitim ayrı bir Python sürecinde çalışır: biri çökse bile diğerleri devam eder, GPU belleği her
eğitimden sonra tamamen boşalır. Günlükler results/logs/<run>.log dosyasına yazılır.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.train import RUNS_DIR, Config  # noqa: E402

# Veri oranı → tohumlar. Az veride sonuçlar daha çok dalgalandığı için %1 ve %5'te 5 tohum.
GRID_SEEDS: dict[float, tuple[int, ...]] = {
    0.01: (0, 1, 2, 3, 4),
    0.05: (0, 1, 2, 3, 4),
    0.10: (0, 1, 2),
    0.25: (0, 1, 2),
    1.00: (0, 1, 2),
}


def grid(model: str, width: float, fractions: list[float] | None = None, max_seeds: int | None = None,
         **extra) -> list[Config]:
    """Önce tam veri (kabul kriteri ve referans), sonra küçükten büyüğe oranlar; her oranda tohum sırasıyla.

    fractions / max_seeds ızgaranın bir kısmını seçer (T/α taraması, ek deneyler); extra → Config alanları.
    """
    order = [1.0] + sorted(f for f in GRID_SEEDS if f < 1)
    if fractions:
        order = [f for f in order if any(abs(f - x) < 1e-9 for x in fractions)]
    return [Config(model=model, width=width, train_fraction=f, seed=s, **extra)
            for f in order for s in GRID_SEEDS[f][:max_seeds]]


def command(cfg: Config) -> list[str]:
    cmd = [sys.executable, "-m", "src.train", "--model", cfg.model, "--seed", str(cfg.seed),
           "--train-fraction", f"{cfg.train_fraction:g}", "--width", f"{cfg.width:g}",
           "--freeze", cfg.freeze, "--input-size", str(cfg.input_size)]
    cmd += ["--no-augment"] if not cfg.augment else []
    cmd += ["--scratch"] if not cfg.pretrained else []
    if cfg.kd_teacher:
        cmd += ["--kd-teacher", cfg.kd_teacher, "--kd-temperature", f"{cfg.kd_temperature:g}",
                "--kd-alpha", f"{cfg.kd_alpha:g}"]
    return cmd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["teacher", "student", "mlp"])
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--no-augment", action="store_true", help="D5: veri artırmasız")
    p.add_argument("--scratch", action="store_true", help="D1: öğretmeni ImageNet ağırlıkları olmadan başlat")
    p.add_argument("--fractions", type=float, nargs="*", help="yalnızca bu oranlar (örn. 0.01 0.05)")
    p.add_argument("--max-seeds", type=int, default=None, help="her orandan en fazla bu kadar tohum")
    p.add_argument("--freeze", default="none", choices=["none", "layer4", "head"])
    p.add_argument("--input-size", type=int, default=0)
    p.add_argument("--kd-teacher", default="", choices=["", "same", "full"])
    p.add_argument("--kd-temperature", type=float, default=4.0)
    p.add_argument("--kd-alpha", type=float, default=0.9)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    runs = grid(a.model, a.width, a.fractions, a.max_seeds, freeze=a.freeze, input_size=a.input_size,
                kd_teacher=a.kd_teacher, kd_temperature=a.kd_temperature, kd_alpha=a.kd_alpha,
                augment=not a.no_augment, pretrained=not a.scratch)
    todo = [c for c in runs if not (RUNS_DIR / f"{c.run_name}.json").exists()]
    print(f"{len(runs)} eğitim tanımlı, {len(runs) - len(todo)} tanesi zaten bitmiş, {len(todo)} çalışacak.", flush=True)
    if a.dry_run:
        print("\n".join(c.run_name for c in todo))
        return

    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    failed = []
    for i, cfg in enumerate(todo, 1):
        t0 = time.time()
        print(f"[{i}/{len(todo)}] {cfg.run_name} başladı ({time.strftime('%H:%M')})", flush=True)
        with open(log_dir / f"{cfg.run_name}.log", "w", encoding="utf-8") as log:
            code = subprocess.run(command(cfg), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        if code != 0:
            failed.append(cfg.run_name)
        status = "tamam" if code == 0 else f"HATA (çıkış kodu {code})"
        print(f"[{i}/{len(todo)}] {cfg.run_name} {status}, {(time.time() - t0) / 60:.1f} dk", flush=True)
    print("Bitti." + (f" Başarısız: {failed}" if failed else " Hepsi başarılı."))


if __name__ == "__main__":
    main()
