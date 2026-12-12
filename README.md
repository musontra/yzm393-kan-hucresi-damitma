# Kan Hücresi Sınıflandırmasında Bilgi Damıtma

YZM393 Yapay Sinir Ağları dönem projesi (Samsun Üniversitesi, 2026–2027 Güz).

ImageNet ön eğitimli **ResNet-50 öğretmenden**, çok daha küçük **hafif CNN öğrencilere** (1× genişlik: 584 bin, 0,25× genişlik: 37 bin parametre)
bilgi damıtma (knowledge distillation) uygulanır. Damıtılmış öğrenci, damıtma olmadan eğitilen
öğrenciyle karşılaştırılır (makro-F1, model boyutu, çıkarım süresi). Ardından **Grad-CAM** ile
öğrencinin karar verirken öğretmenle aynı bölgelere bakıp bakmadığı incelenir.

- **Veri:** BloodMNIST (MedMNIST v2), 17.092 görüntü, 8 sınıf, 128×128 RGB, CC BY 4.0
- **Bölme:** Resmi eğitim / doğrulama / test bölmesi. Bölmeler arası birebir kopyalar doğrulama ve
  testten çıkarıldı (sızıntı ayıklama): 11.959 / 1.709 / 3.415
- **Az veri:** Eğitim kümesinin %1, %5, %10, %25 ve %100'ü (sınıf oranları korunarak, seed'e bağlı)

## Deney protokolü

- Her eğitim sabit **5.640 adım** sürer (veri oranından bağımsız), öğrenme oranı adım başına kosinüs
  ile azalır, erken durdurma yoktur ve **son adımdaki** model raporlanır.
- Seed sayısı: %1 ve %5 için 5, diğer oranlar için 3.
- Hiperparametre seçimi (T, α) yalnızca doğrulama kümesinde yapılır; **test kümesi en sonda bir kez**
  kullanılır (`scripts/evaluate_test.py`).
- Damıtma kaybı: `L = α·T²·KL(öğretmen_T ‖ öğrenci_T) + (1−α)·CE`. Öğretmen dondurulmuştur ve
  öğrenciyle aynı artırılmış görüntüyü görür. Ana deneyde öğretmen, öğrenciyle aynı veri alt kümesinde
  eğitilmiştir (öğrenci, öğretmenin görmediği etiketli veriyi görmez).

## Yeniden üretme

```bash
python scripts/run_grid.py --model teacher                     # öğretmen ızgarası (19 eğitim)
python scripts/run_grid.py --model student --width 1           # damıtmasız öğrenci 1×
python scripts/run_grid.py --model student --width 0.25        # damıtmasız öğrenci 0,25×
python scripts/run_grid.py --model student --width 0.25 --kd-teacher same --kd-temperature 1 --kd-alpha 0.5
python scripts/evaluate_test.py                                # test kümesi (tek seferlik)
python scripts/benchmark_speed.py                              # CPU/GPU çıkarım süresi
python scripts/gradcam_analysis.py --kd kd-T1-a0.5             # Grad-CAM uyum analizi
python scripts/make_tables.py --kd kd-T1-a0.5                  # tablolar -> results/summary.md
```

`run_grid.py` bitmiş eğitimleri atlar; yarıda kalırsa aynı komutla kaldığı yerden devam eder.

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `src/` | Veri, modeller, eğitim döngüsü, damıtma kaybı, Grad-CAM |
| `scripts/` | Izgara çalıştırma, test değerlendirmesi, hız ölçümü, Grad-CAM analizi, tablolar |
| `tests/` | pytest birim testleri |
| `notebooks/` | Veri inceleme ve grafikler |
| `results/` | Eğitim sonuçları (`runs/`), test sonuçları (`test/`), grafikler, özet tablo (`summary.md`) |
| `checkpoints/`, `data/` | Eğitilmiş modeller ve veri (depoya eklenmez) |

## Kurulum

```bash
pip install -r requirements.txt
```

Donanım: NVIDIA RTX 4050 Laptop (6 GB), Python 3.11, PyTorch 2.5.1 (CUDA 11.8).

## Kaynaklar

- Hinton vd., *Distilling the Knowledge in a Neural Network*, 2015
- Yang vd., *MedMNIST v2*, Scientific Data, 2023
- Selvaraju vd., *Grad-CAM*, ICCV 2017

Kod geliştirmede yapay zekâ asistanından (Claude) yararlanılmıştır.
