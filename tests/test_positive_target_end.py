"""Positive target termination can be varied without changing other labels."""
from dataclasses import replace

import pytest

from songe.config import training_fingerprint
from songe.sleep.prompts import positive_target_end_mask

POSITIVE = {"practice": True, "hindsight": [{"role": "user", "content": "a scoped lesson"}],
            "teacher_answer": {"content": "A complete answer.", "finished": True}}


def test_only_the_complete_positive_target_end_can_be_omitted():
    y = [11, 22, 33]
    assert positive_target_end_mask(POSITIVE, y, [33], False) == [True, True, False]
    assert positive_target_end_mask(POSITIVE, y, [33]) is None
    for step in (POSITIVE | {"practice": False}, POSITIVE | {"contrast": True},
                 POSITIVE | {"hindsight": []},
                 POSITIVE | {"teacher_answer": {"content": "unfinished", "finished": False}}):
        assert positive_target_end_mask(step, y, [33], False) is None
    assert positive_target_end_mask(POSITIVE, y, [44], False) is None
    assert positive_target_end_mask(POSITIVE, [33], [33], False) is None


def test_an_end_loss_change_invalidates_the_saved_training_policy(config):
    assert training_fingerprint(config) != training_fingerprint(replace(config, forced_target_end_loss=False))


def test_torch_target_mask_preserves_other_gradients_and_the_normalizer():
    torch = pytest.importorskip("torch")
    from songe.backends.torch import target_loss

    logits = torch.tensor([[1., 2., 3.], [3., 2., 1.], [2., 1., 3.]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0, 1, 2])
    full = target_loss(logits, target)
    keep = torch.tensor([True, True, False])
    masked = target_loss(logits, target, keep)
    original = torch.autograd.grad(full, logits, retain_graph=True)[0]
    changed = torch.autograd.grad(masked, logits)[0]
    torch.testing.assert_close(changed[:2], original[:2], rtol=1e-12, atol=1e-12)
    assert torch.count_nonzero(changed[-1]) == 0
    expected = torch.nn.functional.cross_entropy(logits[-1:], target[-1:]) / len(target)
    torch.testing.assert_close(full - masked, expected)
    # A terminal label can occupy a chunk of its own; no empty-mean NaN.
    terminal = target_loss(logits[-1:], target[-1:], keep[-1:])
    assert terminal.item() == 0


def test_mlx_target_mask_preserves_other_gradients_and_the_normalizer():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from songe.backends.mlx import target_loss

    logits = mx.array([[1., 2., 3.], [3., 2., 1.], [2., 1., 3.]])
    target = mx.array([0, 1, 2])
    keep = mx.array([True, True, False])
    def full(z):
        return target_loss(mx, nn, z, target)

    def masked(z):
        return target_loss(mx, nn, z, target, keep)

    a, b = mx.grad(full)(logits), mx.grad(masked)(logits)
    assert mx.allclose(a[:2], b[:2]).item()
    assert mx.all(b[-1] == 0).item()
    expected = nn.losses.cross_entropy(logits[-1:], target[-1:], reduction="mean") / len(target)
    assert mx.allclose(full(logits) - masked(logits), expected).item()
    assert target_loss(mx, nn, logits[-1:], target[-1:], keep[-1:]).item() == 0
