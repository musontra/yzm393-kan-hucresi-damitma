"""Grad-CAM dikkat uyumu: damıtılmış öğrenci, öğretmenin baktığı yerlere damıtmasız öğrenciden daha çok mu bakıyor?

Her (veri oranı, tohum) için öğretmen ve dört öğrencinin (1× / 0,25×, damıtmalı / damıtmasız) Grad-CAM
haritaları TEST kümesinden sabit bir örneklemde (sınıf başına n görüntü) çıkarılır. Hedef sınıf GERÇEK
etikettir: bütün modellere "bu sınıfın kanıtını nerede görüyorsun?" diye aynı soru sorulur.
Uyum ölçüleri: Pearson korelasyonu ve en sıcak %20 bölgenin IoU'su (src/gradcam.py).

Kullanım:  python scripts/gradcam_analysis.py --kd kd-T4-a0.9
Çıktılar:  results/gradcam/alignment.json, results/figures/06_gradcam_uyum.png, 07_gradcam_ornekler.png
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_grid import GRID_SEEDS  # noqa: E402
from src.data import CLASSES, load_arrays, find_leaked_indices  # noqa: E402
from src.gradcam import energy_in_mask, grad_cam, otsu_mask, pearson, top_iou  # noqa: E402
from src.train import RUNS_DIR, load_trained  # noqa: E402

OUT_DIR, FIG_DIR = ROOT / "results" / "gradcam", ROOT / "results" / "figures"


def test_sample(n_per_class: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Kopyaları ayıklanmış test kümesinden sınıf başına n görüntü (sabit tohum)."""
    arrays = load_arrays()
    images, labels = arrays["test"]
    keep = np.setdiff1d(np.arange(len(labels)), find_leaked_indices(arrays)["test"])
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(keep[labels[keep] == c], n_per_class, replace=False)
                          for c in range(len(CLASSES))])
    x = torch.from_numpy(np.ascontiguousarray(images[idx].transpose(0, 3, 1, 2)))
    return x, torch.from_numpy(labels[idx])


def cams(run: str, x: torch.Tensor, y: torch.Tensor, device: torch.device, bs: int = 20) -> torch.Tensor:
    """Küçük parçalarla: 6 GB GPU'da ResNet-50 geri yayılımı 50'lik parçalarda arada bir bellek hatası verdi."""
    model = load_trained(run, device).float()
    out = torch.cat([grad_cam(model, x[i:i + bs].to(device), y[i:i + bs]) for i in range(0, len(x), bs)])
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def student_runs(frac: float, seed: int, kd: str) -> dict[str, str]:
    f = f"_frac{frac:g}" if frac < 1 else ""
    return {"student": f"student{f}_s{seed}", f"student_{kd}": f"student_{kd}{f}_s{seed}",
            "student_w0.25": f"student_w0.25{f}_s{seed}", f"student_w0.25_{kd}": f"student_w0.25_{kd}{f}_s{seed}"}


def plot_alignment(rows: list[dict], kd: str, mask_area: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    panels = [("pearson", "Öğretmenle uyum (Pearson)"), ("iou", "Öğretmenle uyum (en sıcak %20 IoU)"),
              ("in_mask", "Isı enerjisinin hücre maskesi içindeki oranı")]
    for ax, (metric, label) in zip(axes, panels):
        series = [("student", "C1--"), (f"student_{kd}", "C1-"), ("student_w0.25", "C2--"), (f"student_w0.25_{kd}", "C2-")]
        if metric == "in_mask":
            series = [("teacher", "C0-"), *series]
            ax.axhline(mask_area, color="gray", ls=":", label="rastgele bakış (maske alanı)")
        for model, style in series:
            fr = sorted({r["fraction"] for r in rows if r["model"] == model})
            m = [np.mean([r[metric] for r in rows if r["model"] == model and r["fraction"] == f]) for f in fr]
            s = [np.std([r[metric] for r in rows if r["model"] == model and r["fraction"] == f]) for f in fr]
            ax.errorbar([f * 100 for f in fr], m, yerr=s, fmt=style, marker="o", capsize=3,
                        label=model.replace(f"_{kd}", " + damıtma"))
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"])
        ax.set_xlabel("Eğitim verisi oranı (%)")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    fig.suptitle("Grad-CAM dikkat analizi (test örneklemi, tohumlar arası ort ± std)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_gradcam_uyum.png", dpi=150)


def plot_examples(x: torch.Tensor, y: torch.Tensor, maps: dict[str, torch.Tensor], n_per_class: int,
                  title: str) -> None:
    cols = list(maps)
    fig, axes = plt.subplots(len(CLASSES), len(cols) + 1, figsize=(2 * (len(cols) + 1), 2 * len(CLASSES)))
    for c in range(len(CLASSES)):
        i = c * n_per_class                       # her sınıfın örneklemdeki ilk görüntüsü
        img = x[i].permute(1, 2, 0).numpy()
        axes[c, 0].imshow(img)
        axes[c, 0].set_ylabel(CLASSES[c], fontsize=9)
        for j, name in enumerate(cols, 1):
            axes[c, j].imshow(img)
            axes[c, j].imshow(maps[name][i].numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            if name != "öğretmen":
                r = pearson(maps["öğretmen"][i:i + 1], maps[name][i:i + 1])[0]
                axes[c, j].text(3, 12, f"r={r:.2f}", color="white", fontsize=8,
                                bbox=dict(facecolor="black", alpha=0.5, pad=1))
    for j, name in enumerate(["görüntü", *cols]):
        axes[0, j].set_title(name, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIG_DIR / "07_gradcam_ornekler.png", dpi=120)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kd", required=True, help="damıtma eğitimlerinin ad parçası, örn. kd-T4-a0.9")
    p.add_argument("--n-per-class", type=int, default=50)
    p.add_argument("--example-fraction", type=float, default=0.05)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = test_sample(a.n_per_class)
    mask = otsu_mask(x)
    mask_area = float(mask.float().mean())

    rows = []
    for frac, seeds in GRID_SEEDS.items():
        for seed in seeds:
            teacher = f"teacher_frac{frac:g}_s{seed}" if frac < 1 else f"teacher_s{seed}"
            runs = {k: v for k, v in student_runs(frac, seed, a.kd).items() if (RUNS_DIR / f"{v}.json").exists()}
            if not (RUNS_DIR / f"{teacher}.json").exists() or not runs:
                continue
            t_map = cams(teacher, x, y, device)
            maps = {"öğretmen": t_map}
            rows.append({"fraction": frac, "seed": seed, "model": "teacher", "run": teacher, "teacher": teacher,
                         "pearson": 1.0, "iou": 1.0, "in_mask": float(energy_in_mask(t_map, mask).mean())})
            for model, run in runs.items():
                s_map = cams(run, x, y, device)
                maps[model] = s_map
                rows.append({"fraction": frac, "seed": seed, "model": model, "run": run, "teacher": teacher,
                             "pearson": float(pearson(t_map, s_map).mean()), "iou": float(top_iou(t_map, s_map).mean()),
                             "in_mask": float(energy_in_mask(s_map, mask).mean())})
                print(f"{run:45s} Pearson {rows[-1]['pearson']:.3f}  IoU {rows[-1]['iou']:.3f}  "
                      f"maske içi {rows[-1]['in_mask']:.3f}", flush=True)
            if abs(frac - a.example_fraction) < 1e-9 and seed == 0:
                plot_examples(x, y, maps, a.n_per_class,
                              f"Grad-CAM örnekleri, %{frac * 100:g} veri, tohum 0 (hedef = gerçek sınıf; "
                              f"r = öğretmen haritasıyla Pearson)")

    (OUT_DIR / "alignment.json").write_text(json.dumps({"mask_area": mask_area, "rows": rows}, indent=2,
                                                       ensure_ascii=False), encoding="utf-8")
    plot_alignment(rows, a.kd, mask_area)


if __name__ == "__main__":
    main()
