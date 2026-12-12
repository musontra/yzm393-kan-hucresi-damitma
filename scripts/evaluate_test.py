"""TEST kümesinde son değerlendirme (her eğitim için bir kez). Bütün kararlar doğrulama kümesiyle verildikten
SONRA çalıştırılır; sonuçlara bakılarak hiçbir ayar değiştirilmez.

Kullanım:
    python scripts/evaluate_test.py              # results/runs altındaki bütün eğitimler (bitmişler atlanır)

Çıktı: results/test/<run>.json → {"run", "config", "test": {loss, acc, balanced_acc, macro_f1, macro_auc,
per_class_f1, confusion_matrix}, "test_size"}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import make_loaders  # noqa: E402
from src.metrics import classification_metrics, detailed_metrics, predict  # noqa: E402
from src.train import CKPT_DIR, RUNS_DIR, load_trained  # noqa: E402

TEST_DIR = ROOT / "results" / "test"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = make_loaders(train_fraction=1.0, total_steps=1, num_workers=2)["test"]
    runs = sorted(p for p in RUNS_DIR.glob("*.json") if not (TEST_DIR / p.name).exists())
    print(f"{len(runs)} eğitim değerlendirilecek, test kümesi {len(test_loader.dataset)} görüntü", flush=True)
    for i, path in enumerate(runs, 1):
        r = json.loads(path.read_text(encoding="utf-8"))
        if not (CKPT_DIR / f"{r['run']}.pt").exists():
            print(f"[{i}/{len(runs)}] {r['run']}: ağırlık dosyası yok, atlandı")
            continue
        logits, y = predict(load_trained(r["run"], device), test_loader, device)
        out = {"run": r["run"], "config": r["config"], "test_size": len(y),
               "test": {**classification_metrics(logits, y), **detailed_metrics(logits, y)}}
        (TEST_DIR / path.name).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{i}/{len(runs)}] {r['run']}: test makro-F1 {out['test']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
