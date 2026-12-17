"""Bütün sonuçları rapor tablolarına dönüştürür: results/summary.md ve 05_damitma.png.

- Her koşul (eğitim adının oran ve tohum dışındaki kısmı) × veri oranı için makro-F1 ortalama ± std,
  doğrulama (son adım) ve test kümesinde ayrı ayrı.
- Damıtma etkisi: aynı oran ve tohumdaki damıtmasız öğrenciyle EŞLEŞTİRİLMİŞ fark (aynı alt küme, aynı
  başlangıç) ve eşleştirilmiş t-testi p değeri. Tohum sayısı az (3–5) olduğu için p değerleri yalnızca
  yol gösterici; asıl ölçü farkın büyüklüğü ve tutarlılığıdır (kaç tohumda pozitif).

Kullanım:  python scripts/make_tables.py --kd kd-T4-a0.9
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR, TEST_DIR, FIG_DIR = ROOT / "results" / "runs", ROOT / "results" / "test", ROOT / "results" / "figures"
FRACS = (0.01, 0.05, 0.1, 0.25, 1.0)
# Oranı olmayan ekler (ör. "_noaug") oran parçasından sonra gelebilir: grup adına eklenir.
NAME = re.compile(r"^(?P<group>.+?)(?:_frac(?P<frac>[\d.]+))?(?P<suffix>(?:_[a-z][\w-]*)*)_s(?P<seed>\d+)$")


def load(split: str) -> dict[str, dict[float, dict[int, float]]]:
    """grup → oran → tohum → makro-F1."""
    src, key = (RUNS_DIR, "final_val") if split == "val" else (TEST_DIR, "test")
    out: dict = defaultdict(lambda: defaultdict(dict))
    for f in src.glob("*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        m = NAME.match(r["run"])
        if m and r["config"].get("total_steps", 5640) == 5640:
            out[m["group"] + m["suffix"]][float(m["frac"] or 1)][int(m["seed"])] = r[key]["macro_f1"]
    return out


def cell(vals: dict[int, float]) -> str:
    if not vals:
        return "–"
    v = np.array(list(vals.values()))
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f} ({len(v)})" if len(v) > 1 else f"{v[0]:.4f} (1)"


def table(data: dict, groups: list[str]) -> list[str]:
    lines = ["| Koşul | " + " | ".join(f"%{f * 100:g}" for f in FRACS) + " |",
             "|---|" + "---|" * len(FRACS)]
    for g in groups:
        if g in data:
            lines.append(f"| {g} | " + " | ".join(cell(data[g].get(f, {})) for f in FRACS) + " |")
    return lines


def paired(data: dict, base: str, kd: str) -> list[str]:
    lines = [f"**{kd} − {base}** (eşleştirilmiş: aynı oran ve tohum)", "",
             "| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |", "|---|---|---|---|---|"]
    for f in FRACS:
        a, b = data.get(base, {}).get(f, {}), data.get(kd, {}).get(f, {})
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        d = np.array([b[s] - a[s] for s in seeds])
        p = stats.ttest_rel([b[s] for s in seeds], [a[s] for s in seeds]).pvalue if len(seeds) > 1 else float("nan")
        lines.append(f"| %{f * 100:g} | {len(seeds)} | {d.mean():+.4f} ± {d.std(ddof=1) if len(d) > 1 else 0:.4f} "
                     f"| {(d > 0).sum()}/{len(d)} | {p:.3f} |")
    return lines + [""]


def plot(val: dict, test: dict, kd: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    styles = {"teacher": "C0-", "student": "C1--", f"student_{kd}": "C1-",
              "student_w0.25": "C2--", f"student_w0.25_{kd}": "C2-"}
    for ax, data, title in [(axes[0], val, "Doğrulama"), (axes[1], test, "Test")]:
        for g, st in styles.items():
            fr = [f for f in FRACS if data.get(g, {}).get(f)]
            if not fr:
                continue
            v = [np.array(list(data[g][f].values())) for f in fr]
            ax.errorbar([f * 100 for f in fr], [x.mean() for x in v], yerr=[x.std(ddof=1) if len(x) > 1 else 0 for x in v],
                        fmt=st, marker="o", capsize=3, label=g.replace(f"_{kd}", " + damıtma"))
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"])
        ax.set_xlabel("Eğitim verisi oranı (%)")
        ax.set_title(f"{title} makro-F1 (ort ± std)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Makro-F1")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_damitma.png", dpi=150)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kd", required=True, help="ana damıtma ayarının ad parçası, örn. kd-T4-a0.9")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    val, test = load("val"), load("test")
    main_groups = ["teacher", "student", f"student_{a.kd}", "student_w0.25", f"student_w0.25_{a.kd}", "mlp"]
    extra = sorted(g for g in set(val) | set(test) if g not in main_groups)

    md = ["# Sonuç tabloları (makro-F1)", "", "Hücre: ortalama ± std (tohum sayısı). Doğrulama = son adım.", ""]
    for name, data in [("Doğrulama", val), ("Test", test)]:
        md += [f"## {name}: ana deney", "", *table(data, main_groups), "",
               f"## {name}: ek deneyler ve T/α taraması", "", *table(data, extra), "",
               f"## {name}: damıtma etkisi", "",
               *paired(data, "student", f"student_{a.kd}"), *paired(data, "student_w0.25", f"student_w0.25_{a.kd}"),
               *[line for g in extra if g.startswith("student_w0.25_kd") and g != f"student_w0.25_{a.kd}"
                 for line in paired(data, "student_w0.25", g)]]
    (ROOT / "results" / "summary.md").write_text("\n".join(md), encoding="utf-8")
    plot(val, test, a.kd)
    print("\n".join(md))


if __name__ == "__main__":
    main()
