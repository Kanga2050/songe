from dataclasses import replace

import pytest

from songe.config import Config, training_fingerprint


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_retention_weight_must_be_positive_and_finite(weight):
    with pytest.raises(ValueError, match="distillation objective"):
        Config(retention_weight=weight).validate()


def test_retention_weight_persists_and_invalidates_training_snapshot(tmp_path):
    original = Config()
    changed = replace(original, retention_weight=4.0)
    changed.save(tmp_path)
    assert Config.load(tmp_path).retention_weight == 4.0
    assert training_fingerprint(changed) != training_fingerprint(original)
