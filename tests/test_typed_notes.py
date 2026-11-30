import json

import pytest

from songe import notes, quick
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
