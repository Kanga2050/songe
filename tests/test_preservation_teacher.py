"""A later Night must retain its incumbent's behavior, not regress to base."""
import pytest

from tests.test_torch_backend import backend as backend
from tests.test_torch_backend import step as step

torch = pytest.importorskip("torch")


def test_replay_kl_uses_frozen_incumbent_while_general_rehearsal_keeps_base(backend, step):
    with torch.no_grad():
        for name, value in backend.model.named_parameters():
            if "lora_B" in name:
                value.fill_(0.07)
    backend.snapshot_teacher()
    backend.config.forced_target_loss = False
    sample = step | {"hindsight": [], "teacher_answer": {"content": "correct Answer", "finished": True}}
    replay_loss, grads, count = backend.train_step(sample | {"preservation": True})
    base_loss, _, _ = backend.train_step(sample)
    assert count > 0 and base_loss > 1e-8
    assert abs(replay_loss) < 1e-6
    assert max(g.abs().max().item() for g in grads.values()) < 1e-6
