#!/usr/bin/env bash
# Kalan deneyleri parçalar halinde çalıştırır. Bitmiş eğitimler atlanır;
# bir parça yarıda kesilirse aynı komutla kaldığı yerden devam eder.
#
#   bash scripts/kalan_deneyler.sh 1   # ~4,5 saat: damıtma 0,25x, Seçenek A, D5, MLP
#   bash scripts/kalan_deneyler.sh 2   # ~6,5 saat: damıtma 1x, 224 piksel öğretmen
#   bash scripts/kalan_deneyler.sh 3   # ~4 saat:   D1 öğretmen dondurma / sıfırdan
set -u
export PYTHONIOENCODING=utf-8
G="python scripts/run_grid.py"
KD="--kd-temperature 1 --kd-alpha 0.5"

case "${1:-}" in
  1)
    echo "== Damitma 0,25x"; $G --model student --width 0.25 --kd-teacher same $KD
    echo "== Secenek A";     $G --model student --width 0.25 --fractions 0.01 0.05 --kd-teacher full $KD
    echo "== D5";            $G --model student --width 0.25 --no-augment --fractions 1 0.05 --max-seeds 3
    echo "== MLP";           $G --model mlp --max-seeds 3
    ;;
  2)
    echo "== Damitma 1x";    $G --model student --width 1 --kd-teacher same $KD
    echo "== 224 piksel";    $G --model teacher --input-size 224 --fractions 0.01 --max-seeds 3
    ;;
  3)
    echo "== D1 head";       $G --model teacher --freeze head --fractions 1 0.01 --max-seeds 3
    echo "== D1 layer4";     $G --model teacher --freeze layer4 --fractions 1 0.01 --max-seeds 3
    echo "== D1 scratch";    $G --model teacher --scratch --fractions 1 0.01 --max-seeds 3
    ;;
  *)
    echo "Kullanim: bash scripts/kalan_deneyler.sh 1|2|3" >&2
    exit 1
    ;;
esac
echo "== PARCA ${1} BITTI"
