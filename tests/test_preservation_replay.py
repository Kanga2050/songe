"""Incumbent replay is opt-in, complete and separate from all held-out continuations."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from songe.config import Config, training_fingerprint
from songe.sleep import preservation
from tests import test_dreams_cycle

dreams = test_dreams_cycle.dreams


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


def test_replay_exchange_ids_never_advance_practice_watermarks(dreams, monkeypatch):
    from songe.sleep import worker
    from tests.test_dreams_cycle import Model

    config, store = dreams
    config.preservation_replay = 8
    replay = {"id": "preserve:old", "conversation": "separate-client-session", "source_id": 90000,
              "preservation": True, "signal_id": "preservation", "tools": [], "hindsight": [],
              "context": [{"role": "user", "content": "What is in the source?"}], "action": {}}
    monkeypatch.setattr(preservation, "recorded", lambda *a, **kw: [])
    monkeypatch.setattr(preservation, "replay", lambda *a: [replay])
    monkeypatch.setattr(preservation, "sessions", lambda *a: {})
    original = Model.train

    def train(self, pool, anchors, work, progress):
        result = original(self, pool, anchors, work, progress)
        return result | {"trained_revisions": {s["id"]: s["source_id"] for s in pool}}

    monkeypatch.setattr(Model, "train", train)
    worker.run(config, store)
    record = store.nights()[-1]["record"]
    assert record["preservation_replay"] == 1
    assert "preserve:old" in Model.pools[0]
    assert "preserve:old" not in record["practice_revisions"]
    assert record["watermark"] < 90000


def test_calibration_covers_replay_contexts_before_training_admission(store, monkeypatch):
    from songe.sleep import calibration_state

    sample = {"id": "preserve:wide", "conversation": "other", "source_id": 1234,
              "context": [{"role": "user", "content": "source material " * 1000}], "hindsight": []}
    monkeypatch.setattr(preservation, "recorded", lambda *a, **kw: [sample])
    config = Config(preservation_replay=8)
    assert sample in calibration_state.sample_pool(store, config)
    assert calibration_state.sample_revisions(store, config)[sample["id"]] == 1234
    assert sample not in calibration_state.sample_pool(store, replace(config, preservation_replay=0))
