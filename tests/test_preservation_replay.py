"""Incumbent replay is opt-in, complete and separate from all held-out continuations."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from songe.config import Config, training_fingerprint
from songe.sleep import preservation


def test_replay_is_opt_in_and_changes_the_training_identity():
    original = Config()
    assert original.preservation_replay == 0
    assert training_fingerprint(original) != training_fingerprint(replace(original, preservation_replay=8))
    for invalid in [-1, 9, True, 0.5]:
        with pytest.raises(ValueError, match="preservation_replay"):
            Config(preservation_replay=invalid).validate()


def test_replay_keeps_complete_incumbent_answers_and_real_context(monkeypatch):
    short = {"id": "p1", "conversation": "a", "context": [{"role": "user", "content": "real client wrapper"}],
             "hindsight": [], "preservation": True, "teacher_answer": {"content": "80 (from: log)", "finished": True}}
    long = short | {"id": "p2", "teacher_answer": {"content": "x" * 200, "finished": True}}
    calls = []
    monkeypatch.setattr(preservation, "recorded", lambda *a, **kw: calls.append(kw) or [short, long])
    tok = SimpleNamespace(encode=lambda text, **kw: list(text))
    assert preservation.replay(None, tok, Config()) == [] and not calls
    rows = preservation.replay(None, tok, Config(preservation_replay=8, forced_tokens=100))
    assert len(rows) == 1 and rows[0]["context"] == short["context"]
    assert rows[0]["teacher_answer"] == short["teacher_answer"]
    assert rows[0]["signal_id"] == "preservation" and not rows[0]["hindsight"]
    assert calls == [{"checking": False, "limit": 8}]
