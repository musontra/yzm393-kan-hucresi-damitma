"""Boşta makinede tahmin hızı ölçümü (eğitim sırasında ölçülen hızlar diğer yükten etkilenmiş olabilir).

Hız ağırlıkların değerine değil mimariye bağlıdır; bu yüzden rastgele ağırlıklı modeller ölçülür.
Her ölçüm `repeats` kez tekrarlanır, ortanca (medyan) raporlanır.

Kullanım:  python scripts/benchmark_speed.py
Çıktı:     results/speed.json → {model: {params, size_mb, cpu_ms_bs1, cpu1_ms_bs1, gpu_ms_bs1, gpu_ms_bs128}}
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import inference_ms_per_image  # noqa: E402
from src.models import build_model, count_params, model_size_mb  # noqa: E402

MODELS = {
    "mlp": dict(name="mlp"),
    "student_w0.25": dict(name="student", width=0.25),
    "student_w0.5": dict(name="student", width=0.5),
    "student": dict(name="student", width=1.0),
    "teacher": dict(name="teacher", pretrained=False),
}


def median_ms(model: torch.nn.Module, device: torch.device, repeats: int = 5, **kw) -> float:
    return round(statistics.median(inference_ms_per_image(model, device, **kw) for _ in range(repeats)), 4)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    threads = torch.get_num_threads()
    report = {"_env": {"cpu_threads": threads, "torch": torch.__version__,
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    for key, spec in MODELS.items():
        model = build_model(**spec).eval()
        r = {"params": count_params(model), "size_mb": round(model_size_mb(model), 3)}
        r["cpu_ms_bs1"] = median_ms(model, torch.device("cpu"), iters=100)
        torch.set_num_threads(1)                    # tek çekirdek: düşük güçlü cihaz yaklaşımı
        r["cpu1_ms_bs1"] = median_ms(model, torch.device("cpu"), iters=30 if key == "teacher" else 100)
        torch.set_num_threads(threads)
        if torch.cuda.is_available():
            gpu = torch.device("cuda")
            r["gpu_ms_bs1"] = median_ms(model, gpu, iters=200)
            r["gpu_ms_bs128"] = median_ms(model, gpu, batch_size=128, iters=30)
            model.cpu()
        report[key] = r
        print(key, r, flush=True)
    (ROOT / "results" / "speed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
