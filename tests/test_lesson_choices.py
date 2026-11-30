"""The user's choices about lessons: off (for every later Dream), their own
wording (prompt and practice), the Deep Dream panel's data, and reading in
short pauses so lessons are there before any Dream."""

import json
import time
from types import SimpleNamespace

import pytest

from songe import lessons, quick
from songe.practice import pool
from songe.practice import store as practice
from tests.test_quick import add_signal

COMMITS = "Always use Conventional Commits for commit messages, including a body saying why."
READMES = "Keep every README under 30 lines."


@pytest.fixture(autouse=True)
def one_session_is_enough(config):
    config.quick_min_sessions = 1


def two_lessons(store):
    add_signal(store, "c1", COMMITS, exchanges={"1": 1}, session="s1")
    add_signal(store, "c2", COMMITS, exchanges={"2": 2}, session="s2")
    add_signal(store, "r1", READMES, exchanges={"3": 3}, session="s3")


def scene(store, signal_id, n=1):
    row = {"id": f"{signal_id}#v{n}", "signal_id": signal_id, "messages": [{"role": "user", "content": "x"}],
           "tools": [], "teacher_note": "note"}
    with store.connect() as db:
        db.execute("INSERT INTO practice VALUES (?,?,?,?,1,NULL,?)",
                   (row["id"], store.model_id, signal_id, json.dumps(row), time.time()))


def test_the_panel_lists_what_a_deep_dream_would_train(config, store):
    two_lessons(store)
    scene(store, "c1")
    panel = lessons.deep_lessons(store)
    assert panel["on"] == 2 and panel["unread"] == 0
    commits = next(lesson for lesson in panel["lessons"] if lesson["text"] == COMMITS)
    # The same correction twice is one lesson, with its evidence.
    assert commits["corrections"] == 2 and commits["conversations"] == 2 and commits["scenes"] == 1
    assert commits["off"] is False and commits["edited"] is False


def test_a_lesson_turned_off_stays_out_of_practice_training_and_the_prompt(config, store):
    two_lessons(store)
    quick.quick_dream(store, config)
    assert any(lesson["text"] == COMMITS for lesson in quick.active(store))
    scene(store, "c1")
    lessons.set_off(store, "c2", True)  # any signal of the lesson names all of it
    assert lessons.off_ids(store) == {"c1", "c2"}
    # Not practised, its written scenes not trained, out of the prompt now...
    assert {s["id"] for s in practice.lesson_signals(store)} == {"r1"}
    assert [s for s, _ in practice.wanted(store, 3)][0]["id"] == "r1"
    assert pool.practice_steps(store, "train") + pool.practice_steps(store, "held_out") == []
    assert all(lesson["text"] != COMMITS for lesson in quick.active(store))
    # ...and in every later Dream, a new correction on it included.
    add_signal(store, "c3", COMMITS, exchanges={"4": 4}, session="s4")
    quick.quick_dream(store, config)
    assert all(lesson["text"] != COMMITS for lesson in quick.active(store))
    assert "c3" not in {s["id"] for s in practice.lesson_signals(store)}
    listed = next(lesson for lesson in lessons.deep_lessons(store)["lessons"] if lesson["text"] == COMMITS)
    assert listed["off"] is True and lessons.deep_lessons(store)["on"] == 1
    # On again: it takes part as before (it was never "removed").
    lessons.set_off(store, "c1", False)
    assert {"c1", "c2"} <= {s["id"] for s in practice.lesson_signals(store)}
    quick.quick_dream(store, config)
    assert any(lesson["text"] == COMMITS for lesson in quick.active(store))


def test_the_users_wording_is_used_by_the_prompt_and_practice(config, store):
    two_lessons(store)
    quick.quick_dream(store, config)
    scene(store, "c1")
    mine = "Commit messages follow Conventional Commits: type: subject, at most 50 characters, then a body."
    lessons.edit(store, "c1", mine)
    # Practice is written from the user's words, and old scenes go to be written again.
    written = {s["id"]: s for s in practice.lesson_signals(store)}
    assert written["c1"]["lesson"] == mine and written["c2"]["lesson"] == mine
    assert written["c1"]["lesson_read"] == COMMITS
    assert practice.practice(store) == []
    # In the prompt now, and kept by the next Quick Dream as written.
    assert any(lesson["text"] == mine and lesson.get("edited") for lesson in quick.active(store))
    quick.quick_dream(store, config)
    assert any(lesson["text"] == mine for lesson in quick.active(store))
    assert next(lesson for lesson in lessons.deep_lessons(store)["lessons"] if lesson["id"] in {"c1", "c2"})["edited"]
    with pytest.raises(ValueError):
        lessons.edit(store, "c1", "   ")
    with pytest.raises(ValueError):
        lessons.edit(store, "nope", "x")


def test_a_prompt_lesson_can_be_reworded_and_turned_off_by_its_own_id(config, store):
    add_signal(store, "p1", "Use pnpm for packages, never npm.")
    quick.quick_dream(store, config)
    lesson = quick.active(store)[0]
    lessons.edit(store, lesson["id"], "Use pnpm, never npm or yarn.")
    assert quick.active(store)[0]["text"] == "Use pnpm, never npm or yarn."
    lessons.set_off(store, lesson["id"], True)
    assert quick.active(store) == []
    assert "Use pnpm, never npm or yarn." not in quick.state(store)["removed"]  # off is not removed


def test_a_label_never_cuts_a_rule_short():
    rule = "Format commit messages as Conventional Commits, including a body that says why the change was made."
    assert lessons.label(rule) == rule  # quick.shorten cut ", including …": the whole rule
    long = "Use British spelling in every comment and document. " * 4
    assert lessons.label(long) == "Use British spelling in every comment and document."
    words = "word " * 60
    assert lessons.label(words).endswith("…") and len(lessons.label(words)) <= lessons.LABEL + 1


async def test_the_controls_turn_lessons_off_edit_them_and_save_the_auto_start(config, store):
    import httpx

    from songe.proxy import create_app

    two_lessons(store)
    app = create_app(config, store, scheduler=SimpleNamespace(active_model=None))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        off = await client.post("/api/control", json={"action": "lesson_off", "id": "r1", "off": True})
        assert off.json()["ok"] and off.json()["off"] is True
        edited = await client.post("/api/control", json={"action": "edit_lesson", "id": "c1", "text": "Use commits."})
        assert edited.json()["label"] == "Use commits."
        assert (await client.post("/api/control", json={"action": "lesson_off", "id": "r1"})).status_code == 400
        saved = await client.patch("/api/settings", json={"deep_auto_start": True})
        assert saved.json()["deep_auto_start"] is True
        assert (await client.patch("/api/settings", json={"deep_auto_start": "yes"})).status_code == 400
        state = (await client.get("/api/state")).json()
    model = next(m for m in state["cycle"]["models"].values() if m)
    panel = model["deep_lessons"]
    assert panel["on"] == 1 and {lesson["text"] for lesson in panel["lessons"]} == {"Use commits.", READMES}
    # The Now line's count comes from the same list as the panel: they agree.
    assert model["waiting"]["total"] == panel["on"] == 1
    assert [w["id"] for w in model["waiting"]["lessons"]] == [lesson["id"] for lesson in panel["lessons"] if not lesson["off"]]


# ---- Reading in short pauses ----

def quiet_for(scheduler, seconds, *, requested=False):
    scheduler.last_traffic = time.monotonic() - seconds
    scheduler.installation_store.set("requested_sleep", requested)


def dream_scheduler(config, store, monkeypatch):
    from songe import schedule
    from tests.test_reading import scheduler_for

    config.learning = "dreams"
    scheduler, _ = scheduler_for(config, store, monkeypatch, loaded=["learner"])
    calls = []

    async def read_sessions(**kw):
        calls.append(kw)
        return 0

    async def nothing(*a, **k):
        return None

    scheduler.read_sessions = read_sessions
    for name in ("sync_served_contexts", "tidy_recordings", "review_replies", "discover_models"):
        monkeypatch.setattr(scheduler, name, nothing)
    monkeypatch.setattr(schedule, "idle_threshold", lambda *a, **k: 60.0)
    scheduler.idle_wait = lambda gaps=None: 60.0
    return scheduler, calls


async def test_a_short_pause_reads_and_a_running_deep_dream_holds_reading_and_quick(config, store, monkeypatch):
    from songe.models import registry

    registry.migrate(config, store)
    registry.observe(config, store, "learner")
    scheduler, calls = dream_scheduler(config, store, monkeypatch)
    quiet_for(scheduler, 5)
    await scheduler.tick()
    assert calls == []  # not yet: under idle_read_seconds
    quiet_for(scheduler, config.idle_read_seconds + 1)
    await scheduler.tick()
    assert calls == [{}]  # reading alone: no practice, no prompt lessons
    # A Deep Dream pressed (or running, or paused partway) holds both the idle
    # reading and the Quick Dream: only its own reading runs.
    calls.clear()
    quiet_for(scheduler, config.quick_quiet_seconds + 1, requested=True)
    assert scheduler.deep_underway() is True
    quiet_for(scheduler, config.quick_quiet_seconds + 1)
    monkeypatch.setattr(scheduler, "deep_underway", lambda requested=None: True)
    await scheduler.tick()
    assert calls == []
