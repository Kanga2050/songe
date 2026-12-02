"""A repeated Dream with fully practised scenes finishes without a worker."""

import time
from types import SimpleNamespace

import pytest

from songe.models import registry
from songe.practice.pool import practice_steps, untrained
from songe.schedule import ModelScheduler
from songe.steps import revision_id
from tests.test_dreams_cycle import add_practice


@pytest.mark.parametrize("growth", [False, True])
async def test_repeat_dream_finishes_before_calibration_with_no_untrained_scenes(
    config, store, monkeypatch, growth,
):
    config.learning = "dreams"
    config.calibration_available = True
    config.min_train = config.min_heldout = config.min_new = 1
    registry.migrate(config, store)
    model = registry.entries(store)[0]["id"]
    registry.support(store, model, "trainable")
    registry.set_auto_dream(store, model, False)
    learner = store.scoped(model)
    add_practice(learner, 10)
    kept = practice_steps(learner)
    assert kept
    learner.set("learning_mode", "dreams")
    learner.set("practice_revisions", {s["id"]: revision_id(s) for s in kept})
    learner.night(None, status="accepted", record={"iterations": 40})
    assert untrained(learner) == []
    store.set("requested_model", model)
    store.set("requested_sleep", True)  # Re-armed after calibration completes.
    scheduler = ModelScheduler(config, store, SimpleNamespace())
    scheduler.last_traffic = time.monotonic() - 100
    scheduler.verdicts_rechecked = True

    async def no_background_work(*args, **kwargs):
        return 0

    for name in ("sync_served_contexts", "tidy_recordings", "review_replies",
                 "read_sessions", "discover_models"):
        monkeypatch.setattr(scheduler, name, no_background_work)
    monkeypatch.setattr("songe.sleep.calibration_state.needs_growth", lambda *a: growth)

    async def must_not_select_or_park():
        pytest.fail("An empty repeat Night reached calibration/model selection")

    monkeypatch.setattr(scheduler, "next_model", must_not_select_or_park)
    await scheduler.tick()

    assert store.get("requested_sleep") is False
    assert store.get("requested_model") is None
    assert learner.get("dream_stopped")["reason"] == "nothing_new"
    from songe.status import practice_wait
    from songe.wording import NOTHING_NEW_TONIGHT

    assert practice_wait(config, store, registry.summaries(config, store)) == NOTHING_NEW_TONIGHT
    assert scheduler.process is None
    assert len(learner.nights()) == 1
    assert untrained(learner) == []  # Never force retraining to make it finish.

    # Fresh practice, a requested rebuild, or a Night still under way must not
    # be mistaken for a completed repeat, even with the same trained pool.
    revisions = learner.get("practice_revisions")
    learner.set("practice_revisions", {})
    assert not scheduler.repeat_has_no_work(model)
    learner.set("practice_revisions", revisions)
    learner.set("deep_rebuild_requested", True)
    assert not scheduler.repeat_has_no_work(model)
    learner.set("deep_rebuild_requested", False)
    learner.night(None, status="interrupted", record={})
    assert not scheduler.repeat_has_no_work(model)
