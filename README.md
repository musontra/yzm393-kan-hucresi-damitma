# Kan Hücresi Sınıflandırmasında Bilgi Damıtma

YZM393 Yapay Sinir Ağları dönem projesi (Samsun Üniversitesi, 2026–2027 Güz).

ImageNet ön eğitimli **ResNet-50 öğretmenden**, yaklaşık 40 kat küçük **hafif bir CNN öğrenciye**
bilgi damıtma (knowledge distillation) uygulanır. Damıtılmış öğrenci, damıtma olmadan eğitilen
öğrenciyle karşılaştırılır (makro-F1, model boyutu, çıkarım süresi). Ardından **Grad-CAM** ile
öğrencinin karar verirken öğretmenle aynı bölgelere bakıp bakmadığı incelenir.

- **Veri:** BloodMNIST (MedMNIST v2), 17.092 görüntü, 8 sınıf, 128×128 RGB, CC BY 4.0
- **Bölme:** Resmi eğitim / doğrulama / test bölmesi (11.959 / 1.712 / 3.421)

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `src/` | Veri, modeller, eğitim döngüsü, damıtma kaybı, Grad-CAM |
| `notebooks/` | Veri inceleme ve grafikler |
| `results/` | Deney sonuçları |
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
