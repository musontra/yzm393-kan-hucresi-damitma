"""src/data.py testleri. Çalıştırma: python -m pytest tests -q"""
import numpy as np
import pytest
import torch

from src.data import (CycleSampler, build_augment, find_leaked_indices, load_arrays, make_loaders,
                      stratified_fraction)


def _fake_split(n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 4, 4, 3), dtype=np.uint8), rng.integers(0, 8, n)


def test_leak_detection_flags_val_and_test_copies_but_not_train():
    train, val, test = _fake_split(5, 0), _fake_split(4, 1), _fake_split(4, 2)
    val[0][2] = train[0][1]
    test[0][0] = train[0][3]
    test[0][3] = val[0][1]
    leaked = find_leaked_indices({"train": train, "val": val, "test": test})
    assert leaked["train"].tolist() == []
    assert leaked["val"].tolist() == [2]
    assert leaked["test"].tolist() == [0, 3]


def test_stratified_fraction_keeps_class_proportions_and_is_seeded():
    labels = np.repeat(np.arange(4), [100, 200, 300, 400])
    idx = stratified_fraction(labels, 0.1, seed=0)
    assert np.bincount(labels[idx]).tolist() == [10, 20, 30, 40]
    assert len(np.unique(idx)) == len(idx)
    # Öğretmen ve öğrenci aynı (oran, tohum) ile aynı alt kümeyi görür; farklı tohum farklı alt küme verir.
    assert np.array_equal(idx, stratified_fraction(labels, 0.1, seed=0))
    assert not np.array_equal(idx, stratified_fraction(labels, 0.1, seed=1))


def test_stratified_fraction_rejects_invalid_fraction():
    with pytest.raises(ValueError):
        stratified_fraction(np.zeros(10, dtype=int), 0, seed=0)


def test_cycle_sampler_visits_every_index_once_per_cycle():
    order = list(CycleSampler(n=10, num_samples=25, seed=0))
    assert len(order) == 25
    assert sorted(order[:10]) == list(range(10)) and sorted(order[10:20]) == list(range(10))
    assert order[:10] != order[10:20]                       # her tur yeniden karıştırılır
    assert order == list(CycleSampler(n=10, num_samples=25, seed=0))


def test_augment_keeps_uint8_and_shape():
    x = torch.randint(0, 256, (3, 128, 128), dtype=torch.uint8)
    out = build_augment()(x)
    assert out.dtype == torch.uint8 and out.shape == (3, 128, 128)


@pytest.fixture(scope="module")
def arrays():
    return load_arrays()


def test_real_data_leak_counts_match_notebook(arrays):
    leaked = find_leaked_indices(arrays)
    assert sorted(leaked["val"].tolist()) == [896, 956, 1485]
    assert sorted(leaked["test"].tolist()) == [1323, 2491, 2664, 2966, 3126, 3218]


def test_train_loader_gives_exact_step_count_at_any_fraction(arrays):
    for frac in (0.01, 1.0):
        loaders = make_loaders(arrays=arrays, batch_size=32, total_steps=7, train_fraction=frac, num_workers=0)
        batches = list(loaders["train"])
        assert len(batches) == 7
        x, y = batches[0]
        assert x.shape == (32, 3, 128, 128) and x.dtype == torch.uint8     # ham görüntü: normalizasyon modelde
        assert y.min() >= 0 and y.max() <= 7
    assert len(loaders["val"].dataset) == 1712 - 3 and len(loaders["test"].dataset) == 3421 - 6


def test_one_percent_subset_has_every_class(arrays):
    loaders = make_loaders(arrays=arrays, total_steps=1, train_fraction=0.01, num_workers=0)
    labels = loaders["train"].dataset.labels.numpy()
    assert set(labels.tolist()) == set(range(8)) and 110 < len(labels) < 130


def test_eval_loaders_are_deterministic(arrays):
    loaders = make_loaders(arrays=arrays, total_steps=1, num_workers=0)
    a, _ = next(iter(loaders["test"]))
    b, _ = next(iter(loaders["test"]))
    assert torch.equal(a, b)
