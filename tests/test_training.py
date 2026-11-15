import numpy as np
import torch

from src.data.transforms import channel_stats
from src.evaluation.metrics import (classification_report, expected_calibration_error,
                                    predictive_entropy, softmax)
from src.models.zoo import SmallCNN
from src.training.trainer import export_best, predict_logits, train_chunk

TCFG = {"batch_size": 16, "lr_max": 0.05, "momentum": 0.9, "nesterov": True, "weight_decay": 5e-4}


def _toy_data(n=96, seed=0):
    """Linearly separable toy images: class k has a bright patch at position k."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    x = rng.integers(0, 60, (n, 32, 32, 3), dtype=np.uint8)
    for i, k in enumerate(y):
        r, c = divmod(int(k), 4)
        x[i, r * 8:(r + 1) * 8, c * 8:(c + 1) * 8, :] = 250
    return x, y


def _data():
    x, y = _toy_data(96, 0)
    xv, yv = _toy_data(40, 1)
    mean, std = channel_stats(x)
    return {"x_train": x, "y_train": y, "x_val": xv, "y_val": yv, "mean": mean, "std": std}


def test_training_reduces_loss(tmp_path):
    torch.manual_seed(0)
    m = SmallCNN(8)
    res = train_chunk(m, _data(), TCFG, epochs=4, seed=0, ckpt_path=tmp_path / "c.pt", max_seconds=60)
    h = res["history"]
    assert res["status"] == "done" and len(h) == 4
    assert h[-1]["train_loss"] < h[0]["train_loss"]


def test_resumption_matches_uninterrupted(tmp_path):
    data = _data()
    torch.manual_seed(0)
    a = SmallCNN(8)
    ra = train_chunk(a, data, TCFG, epochs=2, seed=1, ckpt_path=tmp_path / "a.pt", max_seconds=60)
    torch.manual_seed(0)
    b = SmallCNN(8)
    # max_seconds=0 forces a pause after the first batch; keep resuming until done
    for _ in range(100):
        rb = train_chunk(b, data, TCFG, epochs=2, seed=1, ckpt_path=tmp_path / "b.pt", max_seconds=0)
        if rb["status"] == "done":
            break
    ck = torch.load(tmp_path / "b.pt", weights_only=False)
    b.load_state_dict(ck["model"])
    for pa, pb in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.allclose(pa.float(), pb.float(), atol=1e-5)
    assert abs(ra["history"][-1]["train_loss"] - rb["history"][-1]["train_loss"]) < 1e-5


def test_export_best(tmp_path):
    m = SmallCNN(8)
    train_chunk(m, _data(), TCFG, epochs=2, seed=0, ckpt_path=tmp_path / "c.pt", max_seconds=60)
    meta = export_best(tmp_path / "c.pt", m, tmp_path / "m.pt", tmp_path / "h.json")
    assert (tmp_path / "m.pt").exists() and meta["best_epoch"] in (1, 2)


def test_metrics_on_known_values():
    logits = np.array([[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0], [10.0, 0, 0]])
    y = np.array([0, 1, 2, 1])
    rep = classification_report(logits, y, num_classes=3)
    assert rep["accuracy"] == 0.75
    p = softmax(np.zeros((2, 4)))
    assert np.allclose(predictive_entropy(p), np.log(4))
    # perfectly confident and always right -> ECE ~ 0
    assert expected_calibration_error(np.eye(3), np.arange(3)) < 1e-9


def test_predict_logits_batches_consistently():
    x, _ = _toy_data(30)
    mean, std = channel_stats(x)
    m = SmallCNN(8).eval()
    a = predict_logits(m, x, mean, std, batch_size=7)
    b = predict_logits(m, x, mean, std, batch_size=30)
    assert np.allclose(a, b, atol=1e-5)
