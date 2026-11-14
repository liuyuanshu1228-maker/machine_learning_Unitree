import copy

import pytest

from src.utils.config import ConfigError, deep_merge, load_config, validate


@pytest.mark.parametrize("mode", ["smoke", "quick", "full"])
def test_all_modes_load_and_validate(mode):
    cfg = load_config(mode)
    assert cfg["mode"] == mode
    assert set(cfg["models"]) == {"light", "medium", "heavy"}


def test_smoke_overrides_only_selected_keys():
    base = load_config("quick")
    smoke = load_config("smoke")
    assert smoke["training"]["epochs"]["light"] == 1
    assert smoke["training"]["batch_size"] == base["training"]["batch_size"]


def test_deep_merge_does_not_mutate_inputs():
    a = {"x": {"y": 1, "z": 2}}
    b = {"x": {"y": 5}}
    out = deep_merge(a, b)
    assert out == {"x": {"y": 5, "z": 2}}
    assert a == {"x": {"y": 1, "z": 2}}


def test_invalid_partition_sizes_rejected():
    cfg = copy.deepcopy(load_config("quick"))
    cfg["data"]["partition_sizes"]["train"] = 49000
    with pytest.raises(ConfigError):
        validate(cfg)


def test_unseen_types_must_be_known():
    cfg = copy.deepcopy(load_config("quick"))
    cfg["corruptions"]["seen_types"].append("snow")
    with pytest.raises(ConfigError):
        validate(cfg)


def test_unknown_mode_rejected():
    with pytest.raises(ConfigError):
        load_config("turbo")
