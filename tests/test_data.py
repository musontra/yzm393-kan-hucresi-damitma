"""src/data.py testleri. Çalıştırma: python -m pytest tests -q"""
import numpy as np
import pytest
import torch

from src.data import (NORM_STATS, build_transform, find_leaked_indices, load_arrays,
                      make_loaders, stratified_fraction)


def _fake_split(n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 4, 4, 3), dtype=np.uint8), rng.integers(0, 8, n)


def test_leak_detection_flags_val_and_test_copies_but_not_train():
    train, val, test = _fake_split(5, 0), _fake_split(4, 1), _fake_split(4, 2)
    val[0][2] = train[0][1]           # doğrulama #2 = eğitim #1
    test[0][0] = train[0][3]          # test #0 = eğitim #3
    test[0][3] = val[0][1]            # test #3 = doğrulama #1
    leaked = find_leaked_indices({"train": train, "val": val, "test": test})
    assert leaked["train"].tolist() == []
    assert leaked["val"].tolist() == [2]
    assert leaked["test"].tolist() == [0, 3]


def test_stratified_fraction_keeps_class_proportions():
    labels = np.repeat(np.arange(4), [100, 200, 300, 400])
    idx = stratified_fraction(labels, 0.1, seed=0)
    assert np.bincount(labels[idx]).tolist() == [10, 20, 30, 40]
    assert len(np.unique(idx)) == len(idx)                       # aynı örnek iki kez seçilmez
    assert np.array_equal(idx, stratified_fraction(labels, 0.1, seed=0))   # aynı tohum → aynı alt küme


def test_stratified_fraction_rejects_invalid_fraction():
    with pytest.raises(ValueError):
        stratified_fraction(np.zeros(10, dtype=int), 0, seed=0)


def test_transform_without_augmentation_normalizes_exactly():
    mean, std = NORM_STATS["bloodmnist"]
    img = torch.full((3, 8, 8), 255, dtype=torch.uint8)          # bembeyaz görüntü → 1.0
    out = build_transform("bloodmnist", augment=False)(img)
    assert out.dtype == torch.float32 and out.shape == (3, 8, 8)
    for c in range(3):
        assert torch.allclose(out[c], torch.tensor((1.0 - mean[c]) / std[c]), atol=1e-5)


@pytest.fixture(scope="module")
def arrays():
    return load_arrays()


def test_real_data_leak_counts_match_notebook(arrays):
    leaked = find_leaked_indices(arrays)
    assert sorted(leaked["val"].tolist()) == [896, 956, 1485]
    assert sorted(leaked["test"].tolist()) == [1323, 2491, 2664, 2966, 3126, 3218]


def test_loaders_sizes_shapes_and_label_range(arrays):
    loaders = make_loaders(arrays=arrays, batch_size=64, num_workers=0)
    assert len(loaders["train"].dataset) == 11959
    assert len(loaders["val"].dataset) == 1712 - 3
    assert len(loaders["test"].dataset) == 3421 - 6
    x, y = next(iter(loaders["train"]))
    assert x.shape == (64, 3, 128, 128) and x.dtype == torch.float32
    assert y.min() >= 0 and y.max() <= 7


def test_eval_loaders_are_deterministic(arrays):
    loaders = make_loaders(arrays=arrays, batch_size=32, num_workers=0)
    a, _ = next(iter(loaders["test"]))
    b, _ = next(iter(loaders["test"]))
    assert torch.equal(a, b)          # test kümesinde artırma ve karıştırma yok
