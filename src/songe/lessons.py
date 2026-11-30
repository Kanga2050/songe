"""The user's choices about lessons: which are off, and their own wording.

A lesson is a cluster of signals that teach the same thing (practice.store.
clusters for Deep Dream; a prompt lesson's signals for Quick Dream). The
user can

- turn one off: none of its signals is practised, trained or put in the
  prompt, in this Dream and every later one (automatic ones too), until it is
  turned on again. Unlike quick.remove, nothing is forgotten: on again, it
  takes part as before;
- write its wording: the edited text is the user's own words from then on,
  for the prompt and for practice (and the teacher's note written from it).
  Practice already written from the old wording is dropped, so it is written
  again; its short label derives from the full text without cutting
  specifics out (quick.shorten drops ", including …" qualifiers, which were
  sometimes the whole rule).

State per learner (store scoped to the model), key "lesson_choices":
{"off": [signal ids], "edits": {signal id: text}}. Choices are kept by
signal id: re-reading a session keeps a signal's id when it finds the same
moment again, so a choice outlives a re-read.
"""

from .reading import store as reading
from .reading.rules import SENTENCES

KEY = "lesson_choices"
LABEL = 160  # characters of a label before it is cut at a sentence or word (a full rule usually fits)
TEXT = 600  # characters of an edited lesson, at most


def choices(store):
    saved = store.get(KEY) or {}
    return {"off": list(saved.get("off") or []), "edits": dict(saved.get("edits") or {})}


def off_ids(store):
    return set(choices(store)["off"])


def label(text):
    """A short label for the full lesson: the whole text when it is short, else
    its first sentence when that is short, else cut at a word with an ellipsis.
    Never a part of a sentence passed off as a whole one."""
    text = " ".join(str(text).split())
    if len(text) <= LABEL:
        return text
    first = SENTENCES.split(text)[0]
    if len(first) <= LABEL:
        return first
    return text[:LABEL].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"


def edited(store, signals):
    """The signals with the user's wording in place of the read lesson (the
    read one kept as lesson_read)."""
    edits = choices(store)["edits"]
    if not edits:
        return signals
    out = []
    for s in signals:
        text = edits.get(s["id"])
        out.append(s if text is None else s | {"lesson": text, "short": label(text), "edited": True,
                                               "lesson_read": s.get("lesson")})
    return out


def is_off(group, off):
    """A cluster is off when any of its signals is: a new correction that
    joins a lesson the user turned off does not bring it back."""
    return any(s["id"] in off for s in group)


def deep_lessons(store):
    """What a Deep Dream would practise and train, for the Dream panel and the
    lesson list: the lessons waiting for training (not trained by an adopted
    version), off ones included and marked, the user's wording applied.
    {"lessons": [{id, text, label, corrections, conversations, off, edited,
    scenes}], "on": n, "unread": conversations not read yet}."""
    from .practice import store as practice

    trained = set(store.get("trained_signals") or []) | set(store.get("absorbed_signals") or [])
    off = off_ids(store)
    signals = [s for s in practice.lesson_signals(store, with_off=True) if s["id"] not in trained]
    with store.connect() as db:
        have = dict(db.execute(
            "SELECT signal_id, COUNT(*) FROM practice WHERE model_id=? AND kept=1 GROUP BY signal_id",
            (store.model_id,),
        ).fetchall())
    lessons = []
    for group in practice.clusters(signals, have):
        first = group[0]
        lessons.append({
            "id": first["id"],
            "text": first["lesson"],
            "label": label(first["lesson"]),
            "corrections": len(group),
            "conversations": len({s.get("session") for s in group}),
            "off": is_off(group, off),
            "edited": any(s.get("edited") for s in group),
            "scenes": sum(have.get(s["id"], 0) for s in group),
        })
    lessons.sort(key=lambda lesson: (lesson["off"], -lesson["corrections"]))
    unread = len(reading.pending(store))
    return {"lessons": lessons, "on": sum(1 for lesson in lessons if not lesson["off"]), "unread": unread}


def members(store, lesson_id):
    """Every signal id of the lesson `lesson_id` names: a prompt lesson's id
    (quick), or a signal id of a Deep Dream lesson (its whole cluster)."""
    from . import quick
    from .practice import store as practice

    for lesson in quick.active(store):
        if lesson["id"] == lesson_id:
            return list(lesson["signals"])
    signals = practice.lesson_signals(store, with_off=True)
    for group in practice.clusters(signals):
        ids = [s["id"] for s in group]
        if lesson_id in ids:
            return ids
    if any(s["id"] == lesson_id for s in reading.signals(store)):
        return [lesson_id]
    raise ValueError("Unknown lesson")


def set_off(store, lesson_id, off):
    """Turn a lesson off (or on again). Off, it also leaves the prompt now
    (not as removed: on again, a later Quick Dream can put it back).
    Returns how many signals it covers."""
    from . import quick

    ids = members(store, lesson_id)
    current = choices(store)
    kept = set(current["off"])
    kept = kept | set(ids) if off else kept - set(ids)
    store.set(KEY, current | {"off": sorted(kept)})
    if off:
        quick.drop_signals(store, ids)
    return len(ids)


def edit(store, lesson_id, text):
    """The user's wording for a lesson: used by the prompt and by practice from
    now on. Its practice scenes are dropped so they are written again from it.
    Returns the label."""
    from . import quick

    text = " ".join(str(text or "").split())
    if not text:
        raise ValueError("text: the lesson's wording")
    if len(text) > TEXT:
        raise ValueError(f"text: at most {TEXT} characters")
    ids = members(store, lesson_id)
    current = choices(store)
    store.set(KEY, current | {"edits": current["edits"] | {i: text for i in ids}})
    with store.connect() as db:
        db.execute(
            f"DELETE FROM practice WHERE model_id=? AND signal_id IN ({','.join('?' * len(ids))})",
            (store.model_id, *ids),
        )
    quick.reword(store, ids, text)
    return label(text)
