"""src/models.py ve src/train.py testleri."""
import torch
import torch.nn.functional as F

from src.models import MLP, StudentCNN, build_model, count_params
from src.train import Config, cross_entropy_loss, train_one_epoch


def test_models_output_one_logit_per_class():
    x = torch.randn(4, 3, 128, 128)
    for model in (MLP(), StudentCNN()):
        assert model(x).shape == (4, 8)


def test_student_matches_proposal_size_and_is_much_smaller_than_resnet50():
    n = count_params(StudentCNN())
    assert 550_000 < n < 650_000          # öneride "≈0,6 M" dedik
    assert 23_500_000 / n > 35            # ResNet-50'den ~40 kat küçük


def test_width_multiplier_shrinks_student():
    full, half, quarter = (count_params(StudentCNN(width=w)) for w in (1, 0.5, 0.25))
    assert 3.5 < full / half < 4.5 and 12 < full / quarter < 18     # parametre ≈ kanal²
    assert StudentCNN(width=0.25)(torch.randn(2, 3, 128, 128)).shape == (2, 8)


def test_student_last_block_gives_8x8_maps_for_gradcam():
    feats = StudentCNN().blocks(torch.randn(1, 3, 128, 128))
    assert feats.shape == (1, 128, 8, 8)


def test_unknown_model_name_raises():
    import pytest
    with pytest.raises(ValueError):
        build_model("resnet9000")


def test_training_loop_can_overfit_a_tiny_batch():
    """Akıl sağlığı testi: doğru yazılmış bir döngü 16 görüntüyü ezberleyebilmeli.

    Kayıp düşmüyorsa döngüde bir hata vardır (ör. zero_grad unutulmuş, yanlış etiket).
    """
    torch.manual_seed(0)
    x, y = torch.randn(16, 3, 128, 128), torch.arange(16) % 8
    model = StudentCNN(dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = [(x, y)]
    device = torch.device("cpu")
    first = F.cross_entropy(model(x), y).item()
    for _ in range(40):
        train_one_epoch(model, loader, opt, cross_entropy_loss, device)
    model.eval()
    assert F.cross_entropy(model(x), y).item() < first * 0.1
    assert (model(x).argmax(1) == y).all()


def test_run_name_encodes_experiment_settings():
    assert Config(model="student", seed=3).run_name == "student_s3"
    assert Config(train_fraction=0.1, augment=False, tag="d4").run_name == "student_d4_frac0.1_noaug_s0"
    assert Config(width=0.25, seed=1).run_name == "student_w0.25_s1"
    assert Config(model="mlp", width=0.25).run_name == "mlp_s0"
