"""Izgara sonuçlarını veri oranına göre özetler: ortalama ± standart sapma tablosu ve grafik.

Kullanım:
    python scripts/summarize.py teacher                      # öğretmen
    python scripts/summarize.py teacher student student_w0.25 --out 04_veri_orani.png

Bir ön ek (prefix) yalnızca kendi ızgarasını seçer: "student" ön eki "student_w0.25_..." eğitimlerini
almaz. Değer: SON adımdaki doğrulama makro-F1'i; standart sapma tohumlar arası (ddof=1).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR, FIG_DIR = ROOT / "results" / "runs", ROOT / "results" / "figures"


def grid_name(cfg: dict) -> str:
    """Eğitimin ait olduğu ızgaranın adı, örn. "teacher", "student", "student_w0.25"."""
    name = cfg["model"]
    if cfg["model"] == "student" and cfg["width"] != 1:
        name += f"_w{cfg['width']:g}"
    return name


def is_grid_run(cfg: dict) -> bool:
    """Ek deneyleri (dondurma, sıfırdan, artırmasız, etiketli) ana ızgaradan ayırır."""
    return (cfg.get("freeze", "none") == "none" and cfg.get("pretrained", True) and cfg.get("augment", True)
            and not cfg.get("tag") and cfg["total_steps"] == 5640)


def collect(prefix: str) -> dict[float, list[float]]:
    """Veri oranı → tohumların son doğrulama makro-F1 değerleri."""
    by_frac: dict[float, list[float]] = defaultdict(list)
    for f in RUNS_DIR.glob(f"{prefix}*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if grid_name(r["config"]) == prefix and is_grid_run(r["config"]):
            by_frac[r["config"]["train_fraction"]].append(r["final_val"]["macro_f1"])
    return dict(sorted(by_frac.items()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("prefixes", nargs="+")
    p.add_argument("--out", default=None, help="results/figures altındaki grafik dosyası")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for prefix in a.prefixes:
        data = collect(prefix)
        if not data:
            print(f"{prefix}: sonuç yok")
            continue
        print(f"\n{prefix}\n{'oran':>6} {'n':>2}  makro-F1")
        fracs, means, stds = [], [], []
        for frac, vals in data.items():
            m, s = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            print(f"{frac:>6.0%} {len(vals):>2}  {m:.4f} ± {s:.4f}")
            fracs.append(frac * 100), means.append(m), stds.append(s)
        ax.errorbar(fracs, means, yerr=stds, marker="o", capsize=3, label=prefix)

    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"])
    ax.set_xlabel("Eğitim verisi oranı (%, log ölçek)")
    ax.set_ylabel("Doğrulama makro-F1 (son adım)")
    ax.set_title("Veri oranına göre başarım (ortalama ± std, tohumlar arası)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = FIG_DIR / (a.out or f"04_veri_orani_{'_'.join(a.prefixes)}.png")
    fig.savefig(out, dpi=150)
    print(f"\nGrafik: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
