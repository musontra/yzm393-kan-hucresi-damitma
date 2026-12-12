"""Damıtma kaybı, öğretmenin dondurulması ve damıtma ayarlarının adlandırılması."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.distill import DistillationLoss, kd_loss, load_teacher
from src.models import StudentCNN, TeacherResNet50
from src.train import Config, make_optimizer, teacher_checkpoint, train_step

torch.manual_seed(0)
S, T_, Y = torch.randn(16, 8), torch.randn(16, 8), torch.randint(0, 8, (16,))


def test_alpha_zero_is_plain_cross_entropy():
    assert torch.allclose(kd_loss(S, T_, Y, temperature=4, alpha=0), F.cross_entropy(S, Y))


def test_soft_term_is_zero_when_student_matches_teacher():
    assert kd_loss(T_, T_, Y, temperature=4, alpha=1).abs() < 1e-6


def test_soft_term_equals_manual_kl_times_t_squared():
    t = 3.0
    p, q = F.softmax(T_ / t, 1), F.softmax(S / t, 1)
    manual = (p * (p.log() - q.log())).sum(1).mean() * t * t
    assert torch.allclose(kd_loss(S, T_, Y, temperature=t, alpha=1), manual, atol=1e-5)


def test_soft_term_is_nonnegative():
    assert kd_loss(S, T_, Y, temperature=2, alpha=1) >= 0


@pytest.mark.parametrize("bad", [dict(temperature=0, alpha=0.5), dict(temperature=4, alpha=1.5)])
def test_invalid_hyperparameters_raise(bad):
    with pytest.raises(ValueError):
        kd_loss(S, T_, Y, **bad)


def test_teacher_is_frozen_and_unchanged_during_student_step(tmp_path):
    teacher = TeacherResNet50(pretrained=False)
    ckpt = tmp_path / "t.pt"
    torch.save(teacher.state_dict(), ckpt)
    teacher = load_teacher(ckpt, torch.device("cpu"))
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())

    student = StudentCNN(width=0.25).train()
    opt = make_optimizer(student, Config(model="student", width=0.25))
    x, y = torch.randint(0, 256, (4, 3, 128, 128), dtype=torch.uint8), torch.randint(0, 8, (4,))
    train_step(student, x, y, opt, DistillationLoss(teacher, temperature=4, alpha=0.9))

    # ağırlıklar ve BatchNorm istatistikleri değişmemeli
    assert all(torch.equal(before[k], v) for k, v in teacher.state_dict().items())
    assert all(p.grad is None for p in teacher.parameters())


def test_teacher_input_size_upsamples_but_accepts_128():
    teacher = TeacherResNet50(pretrained=False, input_size=160).eval()
    with torch.no_grad():
        assert teacher(torch.randint(0, 256, (2, 3, 128, 128), dtype=torch.uint8)).shape == (2, 8)


def test_kd_run_names_and_teacher_selection():
    b = Config(model="student", width=0.25, train_fraction=0.05, seed=3, kd_teacher="same",
               kd_temperature=4, kd_alpha=0.9)
    a = Config(model="student", width=0.25, train_fraction=0.01, seed=1, kd_teacher="full",
               kd_temperature=2, kd_alpha=0.5)
    assert b.run_name == "student_w0.25_kd-T4-a0.9_frac0.05_s3"
    assert a.run_name == "student_w0.25_kd-full-T2-a0.5_frac0.01_s1"
    assert teacher_checkpoint(b)[0] == "teacher_frac0.05_s3"     # Seçenek B: aynı alt küme
    assert teacher_checkpoint(a)[0] == "teacher_s0"              # Seçenek A: tam veri
    # damıtmasız adlar değişmemeli (eski sonuçlar atlanmaya devam etsin)
    assert Config(model="student", width=0.25, train_fraction=0.05, seed=3).run_name == "student_w0.25_frac0.05_s3"
    assert Config(model="teacher", input_size=224, train_fraction=0.01).run_name == "teacher_in224_frac0.01_s0"
