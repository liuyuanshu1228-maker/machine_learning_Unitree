import pytest
import torch

from src.models.zoo import (ResNet18Cifar, SmallCNN, build_model, count_parameters,
                            serialized_size_bytes)
from src.utils.config import load_config


@pytest.mark.parametrize("tier", ["light", "medium", "heavy"])
def test_output_shape(tier):
    cfg = load_config("smoke")
    m = build_model(cfg["models"][tier]).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_cost_ordering():
    cfg = load_config("smoke")
    n = {t: count_parameters(build_model(cfg["models"][t])) for t in ("light", "medium", "heavy")}
    assert n["light"] < n["medium"] < n["heavy"]


def test_standard_resnet18_parameter_count():
    # torchvision's ImageNet ResNet-18 has 11.69M parameters; the CIFAR variant with a
    # 3x3 stem and a 10-class head has ~11.17M.
    assert abs(count_parameters(ResNet18Cifar(64)) - 11_173_962) < 1000


def test_unknown_arch_rejected():
    with pytest.raises(ValueError):
        build_model({"arch": "vgg99", "width": 8})


def test_serialized_size_positive():
    assert serialized_size_bytes(SmallCNN(8)) > 4 * count_parameters(SmallCNN(8))


def test_gradients_flow():
    m = SmallCNN(8)
    loss = torch.nn.functional.cross_entropy(m(torch.randn(4, 3, 32, 32)), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())
