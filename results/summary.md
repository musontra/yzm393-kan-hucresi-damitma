# Sonuç tabloları (makro-F1)

Hücre: ortalama ± std (tohum sayısı). Doğrulama = son adım.

## Doğrulama: ana deney

| Koşul | %1 | %5 | %10 | %25 | %100 |
|---|---|---|---|---|---|
| teacher | 0.9154 ± 0.0088 (5) | 0.9726 ± 0.0040 (5) | 0.9841 ± 0.0026 (3) | 0.9895 ± 0.0018 (3) | 0.9925 ± 0.0013 (3) |
| student | 0.9260 ± 0.0058 (5) | 0.9746 ± 0.0046 (5) | 0.9834 ± 0.0036 (3) | 0.9886 ± 0.0010 (3) | 0.9909 ± 0.0007 (3) |
| student_w0.25 | 0.9194 ± 0.0101 (5) | 0.9684 ± 0.0046 (5) | 0.9780 ± 0.0018 (3) | 0.9869 ± 0.0012 (3) | 0.9884 ± 0.0016 (3) |
| student_w0.25_kd-T1-a0.5 | 0.9170 ± 0.0034 (5) | 0.9693 ± 0.0066 (5) | 0.9769 ± 0.0023 (3) | 0.9857 ± 0.0021 (3) | 0.9884 ± 0.0025 (3) |
| mlp | 0.6149 ± 0.0037 (3) | 0.7971 ± 0.0205 (3) | 0.8354 ± 0.0087 (3) | 0.8859 ± 0.0021 (3) | 0.9051 ± 0.0015 (3) |

## Doğrulama: ek deneyler ve T/α taraması

| Koşul | %1 | %5 | %10 | %25 | %100 |
|---|---|---|---|---|---|
| student_w0.25_kd-T1-a0.3 | – | 0.9737 ± 0.0044 (3) | – | – | – |
| student_w0.25_kd-T1-a0.7 | – | 0.9721 ± 0.0027 (3) | – | – | – |
| student_w0.25_kd-T1-a0.9 | – | 0.9723 ± 0.0024 (3) | – | – | – |
| student_w0.25_kd-T2-a0.7 | – | 0.9684 ± 0.0029 (3) | – | – | – |
| student_w0.25_kd-T4-a0.7 | – | 0.9658 ± 0.0052 (3) | – | – | – |
| student_w0.25_kd-T8-a0.7 | – | 0.9673 ± 0.0065 (3) | – | – | – |
| student_w0.25_kd-full-T1-a0.5 | 0.9189 ± 0.0046 (5) | 0.9687 ± 0.0070 (5) | – | – | – |
| student_w0.25_noaug | – | 0.9478 ± 0.0028 (3) | – | – | 0.9864 ± 0.0004 (3) |
| teacher_fz-head | 0.8050 ± 0.0290 (3) | – | – | – | 0.9543 ± 0.0022 (3) |
| teacher_fz-layer4 | 0.8901 ± 0.0029 (3) | – | – | – | 0.9872 ± 0.0015 (3) |
| teacher_scratch | 0.8344 ± 0.0118 (3) | – | – | – | 0.9846 ± 0.0020 (3) |

## Doğrulama: damıtma etkisi

**student_kd-T1-a0.5 − student** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|

**student_w0.25_kd-T1-a0.5 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %1 | 5 | -0.0024 ± 0.0081 | 4/5 | 0.537 |
| %5 | 5 | +0.0009 ± 0.0033 | 3/5 | 0.570 |
| %10 | 3 | -0.0011 ± 0.0005 | 0/3 | 0.068 |
| %25 | 3 | -0.0012 ± 0.0025 | 1/3 | 0.506 |
| %100 | 3 | +0.0000 ± 0.0022 | 1/3 | 0.989 |

**student_w0.25_kd-T1-a0.3 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | +0.0025 ± 0.0065 | 2/3 | 0.569 |

**student_w0.25_kd-T1-a0.7 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | +0.0009 ± 0.0032 | 2/3 | 0.667 |

**student_w0.25_kd-T1-a0.9 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | +0.0010 ± 0.0044 | 2/3 | 0.724 |

**student_w0.25_kd-T2-a0.7 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | -0.0029 ± 0.0052 | 1/3 | 0.439 |

**student_w0.25_kd-T4-a0.7 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | -0.0055 ± 0.0074 | 1/3 | 0.329 |

**student_w0.25_kd-T8-a0.7 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | -0.0040 ± 0.0071 | 1/3 | 0.435 |

**student_w0.25_kd-full-T1-a0.5 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %1 | 5 | -0.0005 ± 0.0080 | 4/5 | 0.899 |
| %5 | 5 | +0.0003 ± 0.0036 | 2/5 | 0.863 |

## Test: ana deney

| Koşul | %1 | %5 | %10 | %25 | %100 |
|---|---|---|---|---|---|
| teacher | 0.9117 ± 0.0052 (5) | 0.9728 ± 0.0021 (5) | 0.9831 ± 0.0011 (3) | 0.9887 ± 0.0009 (3) | 0.9932 ± 0.0009 (3) |
| student | 0.9169 ± 0.0033 (5) | 0.9736 ± 0.0028 (5) | 0.9831 ± 0.0013 (3) | 0.9891 ± 0.0013 (3) | 0.9913 ± 0.0004 (3) |
| student_w0.25 | 0.9138 ± 0.0069 (5) | 0.9645 ± 0.0050 (5) | 0.9754 ± 0.0011 (3) | 0.9843 ± 0.0022 (3) | 0.9877 ± 0.0007 (3) |
| student_w0.25_kd-T1-a0.5 | 0.9115 ± 0.0050 (5) | 0.9674 ± 0.0055 (5) | 0.9749 ± 0.0018 (3) | 0.9841 ± 0.0016 (3) | 0.9878 ± 0.0013 (3) |
| mlp | 0.5959 ± 0.0100 (3) | 0.7805 ± 0.0052 (3) | 0.8168 ± 0.0023 (3) | 0.8777 ± 0.0020 (3) | 0.9018 ± 0.0022 (3) |

## Test: ek deneyler ve T/α taraması

| Koşul | %1 | %5 | %10 | %25 | %100 |
|---|---|---|---|---|---|
| student_w0.25_kd-T1-a0.3 | – | 0.9693 ± 0.0047 (3) | – | – | – |
| student_w0.25_kd-T1-a0.7 | – | 0.9701 ± 0.0026 (3) | – | – | – |
| student_w0.25_kd-T1-a0.9 | – | 0.9703 ± 0.0046 (3) | – | – | – |
| student_w0.25_kd-T2-a0.7 | – | 0.9665 ± 0.0044 (3) | – | – | – |
| student_w0.25_kd-T4-a0.7 | – | 0.9639 ± 0.0043 (3) | – | – | – |
| student_w0.25_kd-T8-a0.7 | – | 0.9647 ± 0.0010 (3) | – | – | – |
| student_w0.25_kd-full-T1-a0.5 | 0.9115 ± 0.0048 (5) | 0.9664 ± 0.0044 (5) | – | – | – |
| student_w0.25_noaug | – | 0.9425 ± 0.0097 (3) | – | – | 0.9876 ± 0.0022 (3) |
| teacher_fz-head | 0.7949 ± 0.0287 (3) | – | – | – | 0.9599 ± 0.0006 (3) |
| teacher_fz-layer4 | 0.8737 ± 0.0071 (3) | – | – | – | 0.9874 ± 0.0015 (3) |
| teacher_scratch | 0.8249 ± 0.0036 (3) | – | – | – | 0.9823 ± 0.0005 (3) |

## Test: damıtma etkisi

**student_kd-T1-a0.5 − student** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|

**student_w0.25_kd-T1-a0.5 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %1 | 5 | -0.0022 ± 0.0051 | 2/5 | 0.379 |
| %5 | 5 | +0.0030 ± 0.0042 | 3/5 | 0.185 |
| %10 | 3 | -0.0005 ± 0.0024 | 2/3 | 0.740 |
| %25 | 3 | -0.0002 ± 0.0037 | 2/3 | 0.935 |
| %100 | 3 | +0.0001 ± 0.0007 | 2/3 | 0.748 |

**student_w0.25_kd-T1-a0.3 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | +0.0029 ± 0.0051 | 2/3 | 0.431 |

**student_w0.25_kd-T1-a0.7 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | +0.0037 ± 0.0034 | 3/3 | 0.197 |

**student_w0.25_kd-T1-a0.9 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | +0.0039 ± 0.0055 | 2/3 | 0.347 |

**student_w0.25_kd-T2-a0.7 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | +0.0001 ± 0.0015 | 1/3 | 0.919 |

**student_w0.25_kd-T4-a0.7 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | -0.0025 ± 0.0010 | 0/3 | 0.051 |

**student_w0.25_kd-T8-a0.7 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %5 | 3 | -0.0018 ± 0.0043 | 1/3 | 0.553 |

**student_w0.25_kd-full-T1-a0.5 − student_w0.25** (eşleştirilmiş: aynı oran ve tohum)

| Oran | n | Fark ort. ± std | Pozitif tohum | p (eşl. t) |
|---|---|---|---|---|
| %1 | 5 | -0.0023 ± 0.0040 | 2/5 | 0.272 |
| %5 | 5 | +0.0020 ± 0.0038 | 3/5 | 0.308 |
