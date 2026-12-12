"""Grad-CAM: çıktı biçimi, dondurulmuş modelde çalışma, benzerlik ölçüleri."""
from __future__ import annotations

import torch

from src.gradcam import energy_in_mask, grad_cam, otsu_mask, pearson, target_layer, top_iou
from src.models import StudentCNN, TeacherResNet50

X = torch.randint(0, 256, (3, 3, 128, 128), dtype=torch.uint8)


def test_student_cam_shape_and_range():
    cam = grad_cam(StudentCNN(width=0.25), X)
    assert cam.shape == (3, 128, 128)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6


def test_cam_works_on_frozen_teacher_and_leaves_no_hook():
    teacher = TeacherResNet50(pretrained=False).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    cam = grad_cam(teacher, X[:2], class_idx=torch.tensor([0, 7]))
    assert cam.shape == (2, 128, 128) and torch.isfinite(cam).all()
    assert not target_layer(teacher)._forward_hooks       # kanca temizlenmiş olmalı


def test_similarity_measures():
    a = torch.rand(4, 128, 128)
    assert abs(pearson(a, a) - 1).max() < 1e-9
    assert abs(pearson(a, -a) + 1).max() < 1e-9
    assert abs(top_iou(a, a) - 1).max() < 1e-9
    left = torch.zeros(1, 10, 10)
    left[..., :5] = torch.linspace(0.5, 1, 50).view(1, 10, 5)
    assert top_iou(left, left.flip(-1))[0] == 0         # sol yarı ↔ sağ yarı: ortak sıcak bölge yok


def test_otsu_finds_dark_cell_and_energy_ratio():
    img = torch.full((1, 3, 64, 64), 230, dtype=torch.uint8)      # açık arka plan
    img[:, :, 20:40, 20:40] = 60                                  # koyu "hücre"
    mask = otsu_mask(img)
    assert mask[0, 30, 30] and not mask[0, 5, 5]
    assert mask[0].sum() == 400
    cam_on, cam_off = mask.float(), (~mask).float()
    assert energy_in_mask(cam_on, mask)[0] == 1 and energy_in_mask(cam_off, mask)[0] == 0
