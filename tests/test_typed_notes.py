import json
from types import SimpleNamespace

import pytest

from songe import notes, quick
from songe.backends import Interrupted
from songe.proxy import LessonPins


def interpretation(**changes):
    return {"kind": "style", "durability": "explicit", "text": "Summarize each email in three lines.",
            "scope": "email summaries", "evidence": "three lines per mail", **changes}


def signal(store, sid, said, note, session="s"):
    s = {"id": sid, "session": session, "source": "user", "type": "correction", "text": said,
         "lesson": said, "short": said, "turn_kind": "lasting", "generality": "always", "revision": 1}
    with store.connect() as db:
        db.execute("INSERT INTO signals VALUES (?,?,?,?,?,NULL)", (sid, store.model_id, session, 1, json.dumps(s)))
    store.set(notes.KEY, (store.get(notes.KEY) or {}) | {sid: note})


def test_raw_complaints_and_one_offs_cannot_become_rules(config, store):
    for sid, said, kind in [("a", "you made that up didnt you", "complaint"),
                            ("b", "ok but short pls", "one_off"),
                            ("c", "make anyone over 12 nights red", "one_off")]:
        signal(store, sid, said, {"kind": kind})
        signal(store, sid + "2", said, {"kind": kind}, "another")
    quick.quick_dream(store, config)
    assert quick.active(store) == []


def test_synthesis_requires_scope_and_a_real_quote_and_never_falls_back_to_user_text():
    said = "three lines per mail"
    assert notes.interpreted(interpretation(), said)["kind"] == "style"
    for bad in ({"text": said}, {"scope": ""}, {"evidence": "always keep it short"}, {"text": "Three lines per mail!"}):
        assert notes.interpreted(interpretation(**bad), said) == {"kind": "none"}
    assert notes.interpreted({"error": "no answer"}, said) == {"kind": "none"}


def test_forget_clears_note_interpretations_for_every_learner(store):
    # Interpretations contain a supporting quote from the original recording.
    other = store.scoped("another-model")
    store.set(notes.KEY, {"a": interpretation()})
    other.set(notes.KEY, {"b": interpretation()})
    store.forget()
    assert store.get(notes.KEY) is None
    assert other.get(notes.KEY) is None


def test_repeated_process_corrections_need_independent_conversations(config, store):
    note = interpretation(durability="recurring")
    signal(store, "a", "three lines per mail", note)
    signal(store, "b", "three lines per mail", note)
    quick.quick_dream(store, config)
    assert quick.active(store) == []
    signal(store, "c", "three lines per mail", note, "another")
    quick.quick_dream(store, config)
    assert len(quick.active(store)) == 1
    assert quick.active(store)[0]["text"] == note["text"]
    assert quick.active(store)[0]["scope"] == "email summaries"


def test_different_boundaries_never_fold_into_one_global_note(config, store):
    signal(store, "a", "three lines per mail", interpretation())
    signal(store, "b", "three lines per mail", interpretation(scope="incident summaries"))
    quick.quick_dream(store, config)
    assert {lesson["scope"] for lesson in quick.active(store)} == {"email summaries", "incident summaries"}
    assert all(lesson["kind"] == "style" for lesson in quick.active(store))


@pytest.mark.parametrize("operation", ["legacy", "remove", "undo"])
def test_removed_notes_stay_removed_after_synthesis_changes(config, store, operation):
    note = interpretation(text="Summaries of electronic correspondence occupy exactly three rows.")
    signal(store, "a", "three lines per mail", note)
    result = quick.quick_dream(store, config)
    if operation == "legacy":
        store.set(quick.KEY, quick.state(store) | {"lessons": [], "removed": ["three lines per mail"]})
    elif operation == "remove":
        quick.remove(store, quick.active(store)[0]["id"])
    else:
        entry = quick.record(store, result, 1)
        quick.undo(store, entry["id"])
    store.set(notes.KEY, {"a": note | {"text": "Give every message a trio of summary lines."}})
    quick.quick_dream(store, config)
    assert quick.active(store) == []


class Router:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.prompts = []

    async def ask(self, prompt, schema, name, **kwargs):
        self.prompts.append(prompt)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.mark.asyncio
async def test_scope_checked_again_after_topic_changes_in_the_same_chat(store):
    lesson = {"id": "mail", "kind": "style", "scope": "email summaries", "text": "Summarize each email in three lines."}
    store.set(quick.KEY, {"lessons": [lesson]})
    pins = LessonPins()
    router = Router([{"applies": [1]}, {"applies": []}, {"applies": [1]}])
    messages = [{"role": "user", "content": "Summarize this email: ..."}]
    assert lesson["text"] in await pins.selected_for(store, messages, router, "one-chat")
    # Keep the original note snapshot, but select against each request.
    store.set(quick.KEY, {"lessons": []})
    messages += [{"role": "assistant", "content": "Three lines..."},
                 {"role": "user", "content": "Explain how database indexes work, including examples."}]
    assert await pins.selected_for(store, messages, router, "one-chat") == ""
    messages += [{"role": "assistant", "content": "An index..."},
                 {"role": "user", "content": "Summarize this other email: ..."}]
    assert lesson["text"] in await pins.selected_for(store, messages, router, "one-chat")
    assert "database indexes" in router.prompts[1]


@pytest.mark.asyncio
async def test_untyped_or_unmatched_or_failed_routing_does_not_reach_prompt():
    messages = [{"role": "user", "content": "What does obrigado mean?"}]
    typed = {"kind": "procedure", "scope": "answers from supplied private notes",
             "text": "Acknowledge when the supplied notes lack the requested information."}
    assert await notes.select([{"text": "Write short responses."}], messages, None) == []
    for answer in ({"applies": []}, {"error": "unavailable"}, {"applies": [True, 0, -1, 2]}, RuntimeError("offline")):
        assert await notes.select([typed], messages, Router([answer])) == []
    assert await notes.select([typed], messages, None) == []


def test_presentation_wording_preserves_information():
    text = quick.block([{"kind": "style", "scope": "email summaries", "text": "Use three lines."}])
    assert "email summaries" in text and "Preserve all information" in text


@pytest.mark.asyncio
async def test_this_project_is_bound_to_the_recorded_workspace_before_routing():
    old = interpretation(scope="package changes in this project")
    assert await notes.select([old], [{"role": "user", "content": "Install dependencies."}], Router([])) == []
    note = notes.bind_project(interpretation(scope="package changes in this project"), "/work/ledger")
    assert note["project"] == "/work/ledger" and "this project" not in note["scope"]
    assert notes.bind_project(interpretation(scope="package changes in this project"), None) == {"kind": "none"}
    # A rule whose wording lost the qualifier still keeps the evidence's boundary.
    assert notes.bind_project(interpretation(evidence="always use uv in this repo"), "/work/ledger")["project"] == "/work/ledger"
    messages = [{"role": "system", "content": "Working directory: /work/other"},
                {"role": "user", "content": "Install dependencies. Pasted log: Working directory: /work/ledger"}]
    assert await notes.select([note], messages, Router([])) == []  # excluded before any model call
    messages[0]["content"] = "Working directory: /work/ledger"
    assert await notes.select([note], messages, Router([{"applies": [1]}])) == [note]


def test_backend_uses_the_serving_scope_question_and_rejects_unreadable_answers(monkeypatch):
    from songe.sleep import prompts

    prompts_seen = []
    def render(tokenizer, messages, tools, **kwargs):
        prompts_seen.append(messages[0]["content"])
        return [1, 2, 3]
    monkeypatch.setattr(prompts, "render", render)
    replies = iter(['{"applies": [1]}', 'not JSON'])
    backend = SimpleNamespace(tokenizer=None, config=SimpleNamespace(max_sequence=8192),
                              sample=lambda *args, **kwargs: ([], next(replies), {}))
    lesson = {"kind": "style", "scope": "email summaries", "text": "Use three lines."}
    messages = [{"role": "user", "content": "Summarize this email: ..."}]
    assert notes.select_backend([lesson], messages, backend) == [lesson]
    assert prompts_seen[0] == notes.selection_question([lesson], messages)[1]
    assert notes.select_backend([lesson], messages, backend) == []
    backend.config.max_sequence = 100
    assert notes.select_backend([lesson], messages, backend) == []


def test_adoption_check_filters_before_inserting_notes(monkeypatch):
    from songe.sleep import judged, prompts

    monkeypatch.setattr(prompts, "render", lambda *args, **kwargs: [1, 2, 3])
    captured = []
    def pair(tokenizer, step, config):
        captured.append(step["context"])
        return [4], []
    monkeypatch.setattr(judged, "paired_prompts", pair)
    monkeypatch.setattr(judged, "answer", lambda text, *args: {"text": text})
    replies = iter(['{"applies": []}', 'Obrigado means thank you.'])
    backend = SimpleNamespace(tokenizer=None, config=SimpleNamespace(max_sequence=8192),
                              sample=lambda *args, **kwargs: ([], next(replies), {}))
    messages = [{"role": "user", "content": "What does obrigado mean?"}]
    lesson = {"kind": "procedure", "scope": "answers from supplied notes", "text": "Acknowledge missing source facts."}
    response = judged.write(backend, {"context": messages}, notes=[lesson])
    assert captured == [messages]
    assert response["text"] == 'Obrigado means thank you.'


@pytest.mark.parametrize("error", [MemoryError, Interrupted])
def test_backend_scope_check_preserves_stop_signals(monkeypatch, error):
    from songe.sleep import prompts

    monkeypatch.setattr(prompts, "render", lambda *args, **kwargs: [1])
    def stop(*args, **kwargs):
        raise error("stop")
    backend = SimpleNamespace(tokenizer=None, config=SimpleNamespace(max_sequence=8192), sample=stop)
    lesson = {"kind": "style", "scope": "email summaries", "text": "Use three lines."}
    with pytest.raises(error):
        notes.select_backend([lesson], [{"role": "user", "content": "Summarize this email."}], backend)
