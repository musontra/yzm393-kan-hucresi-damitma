"""src/models.py ve src/train.py testleri."""
import pytest
import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as T

from src.data import NORM_STATS, load_arrays
from src.models import MLP, Normalize, StudentCNN, TeacherResNet50, build_model, count_params
from src.train import Config, cross_entropy_loss, make_optimizer, train_step


# ---------------------------------------------------------------- normalizasyon eşdeğerliği
@pytest.mark.parametrize("stats", ["bloodmnist", "imagenet"])
def test_in_model_normalization_equals_old_pipeline(stats):
    """Eski hat (data.py: ToDtype(scale) + Normalize) ile yeni hat (ham uint8 → model içinde /255 +
    normalizasyon) gerçek görüntülerde aynı tensörü üretmeli."""
    images = torch.from_numpy(load_arrays()["val"][0][:32].transpose(0, 3, 1, 2).copy())   # (32,3,128,128) uint8
    mean, std = NORM_STATS[stats]
    old = torch.stack([T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)])(im) for im in images])
    new = Normalize(stats)(images)
    assert new.dtype == torch.float32 and new.shape == old.shape
    assert torch.allclose(old, new, atol=1e-5)


def test_each_model_uses_its_own_statistics():
    assert torch.allclose(StudentCNN().norm.mean.flatten(), torch.tensor(NORM_STATS["bloodmnist"][0]))
    assert torch.allclose(TeacherResNet50(pretrained=False).norm.mean.flatten(), torch.tensor(NORM_STATS["imagenet"][0]))


# ---------------------------------------------------------------- modeller
def test_models_output_one_logit_per_class():
    x = torch.randint(0, 256, (2, 3, 128, 128), dtype=torch.uint8)
    for model in (MLP(), StudentCNN(), StudentCNN(width=0.25), TeacherResNet50(pretrained=False)):
        assert model.eval()(x).shape == (2, 8)


def test_student_sizes():
    full, half, quarter = (count_params(StudentCNN(width=w)) for w in (1, 0.5, 0.25))
    assert 550_000 < full < 650_000
    assert 3.5 < full / half < 4.5 and 12 < full / quarter < 18
    assert StudentCNN().blocks(torch.randn(1, 3, 128, 128)).shape == (1, 128, 8, 8)   # Grad-CAM katmanı


def test_teacher_is_resnet50_with_8_classes():
    t = TeacherResNet50(pretrained=False)
    assert 23_000_000 < count_params(t) < 24_000_000 and t.net.fc.out_features == 8


def test_frozen_batchnorm_stays_in_eval_and_keeps_running_stats():
    t = TeacherResNet50(pretrained=False, freeze="layer4").train()
    frozen_bn, trained_bn = t.net.layer3[0].bn1, t.net.layer4[0].bn1
    assert not frozen_bn.training and trained_bn.training
    assert not any(p.requires_grad for p in t.net.layer3.parameters())
    assert all(p.requires_grad for p in t.net.layer4.parameters())
    before_frozen, before_trained = frozen_bn.running_mean.clone(), trained_bn.running_mean.clone()
    t(torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8))
    assert torch.equal(frozen_bn.running_mean, before_frozen)          # donuk: istatistik güncellenmedi
    assert not torch.equal(trained_bn.running_mean, before_trained)    # eğitilen: güncellendi
    t.train()                                                          # tekrar train() çağrısı da bozmamalı
    assert not frozen_bn.training


def test_teacher_optimizer_has_small_backbone_and_large_head_lr():
    t = TeacherResNet50(pretrained=False, freeze="layer4")
    opt = make_optimizer(t, Config(model="teacher", lr=1e-3, lr_backbone=1e-4))
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    assert lrs == {"backbone": 1e-4, "head": 1e-3}
    n_backbone = sum(p.numel() for p in opt.param_groups[0]["params"])
    assert n_backbone == count_params(t.net.layer4)                     # donuk katmanlar optimize edilmez
    head_only = make_optimizer(TeacherResNet50(pretrained=False, freeze="head"), Config(model="teacher"))
    assert [g["name"] for g in head_only.param_groups] == ["head"]


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        build_model("resnet9000")


# ---------------------------------------------------------------- eğitim döngüsü
def test_training_loop_can_overfit_a_tiny_batch():
    """Akıl sağlığı testi: doğru yazılmış bir döngü 16 görüntüyü ezberleyebilmeli."""
    torch.manual_seed(0)
    x, y = torch.randint(0, 256, (16, 3, 64, 64), dtype=torch.uint8), torch.arange(16) % 8
    model = StudentCNN(dropout=0.0).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = F.cross_entropy(model(x), y).item()
    for _ in range(40):
        train_step(model, x, y, opt, cross_entropy_loss)
    model.eval()
    assert F.cross_entropy(model(x), y).item() < first * 0.1
    assert (model(x).argmax(1) == y).all()


def test_run_name_encodes_experiment_settings():
    assert Config(seed=3).run_name == "student_s3"
    assert Config(width=0.25, train_fraction=0.01, seed=1).run_name == "student_w0.25_frac0.01_s1"
    assert Config(model="teacher", train_fraction=0.05, seed=2).run_name == "teacher_frac0.05_s2"
    assert Config(model="teacher", freeze="layer4", pretrained=False).run_name == "teacher_fz-layer4_scratch_s0"
    assert Config(model="mlp", width=0.25).run_name == "mlp_s0"
