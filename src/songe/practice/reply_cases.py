"""Vary source results at a recorded agent reply point, without running tools."""

import asyncio
import copy
import json

from . import prompts
from .checks import check

SCHEMA = {"type": "object", "properties": {"cases": {"type": "array", "items": {
    "type": "object", "properties": {"request": {"type": "string"},
    "results": {"type": "array", "items": {"type": "string"}}},
    "required": ["request", "results"], "additionalProperties": False}}},
    "required": ["cases"], "additionalProperties": False}


def template(request):
    messages = request.get("messages") or []
    latest = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    if latest < 0 or not messages or messages[-1].get("role") != "tool":
        return []
    prefix = [m for m in messages[:latest] if m.get("role") in {"system", "developer"}]
    return copy.deepcopy(prefix + messages[latest:])


def eligible(request, note):
    return note.get("kind") == "style" and bool(request.get("tools")) and bool(template(request))


def render(request, question, results):
    messages = template(request)
    positions = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if not question or len(results) != len(positions) or not all(isinstance(s, str) and s.strip() for s in results):
        return []
    user = next(m for m in messages if m.get("role") == "user")
    user["content"] = question
    for i, text in zip(positions, results, strict=True):
        messages[i]["content"] = text
    return messages


async def write(store, reader, signal, variants, request, items, lessons, focus):
    from .store import save

    source = template(request)
    result_count = sum(m.get("role") == "tool" for m in source)
    written = 0
    # Complete result bodies need more room than a list of short questions.
    for start in range(0, len(variants), 2):
        numbers = variants[start:start + 2]
        prompt = ("Write " + str(len(numbers)) + " different, realistic new cases at this recorded agent reply point. "
                  "Vary the work, evidence, facts and question, not just names. Keep the result formats and supply all facts the request needs. "
                  "Each case has request (the new user message) and results (exactly " + str(result_count) + " replacement tool-result bodies in order). "
                  "The system, tools, call names, IDs and arguments stay fixed. Keep identifiers referenced by the existing calls consistent. "
                  "Do not put a lesson, answer-format instructions, a correct answer or an instruction to fail in any generated request/result. "
                  "These are new source documents, not a transcript to continue. JSON only.\nRecorded wrapper: "
                  + json.dumps(source, ensure_ascii=False) + "\n" + focus)
        got = await reader.ask(prompt, SCHEMA, "dream_reply_cases", temperature=0.8, max_tokens=6000)
        cases = got.get("cases") or []

        async def one(variant, case):
            question = case.get("request") or ""
            messages = render(request, question, case.get("results") or [])
            row = {"id": f"{signal['id']}#v{variant}", "signal_id": signal["id"],
                   "signal": {k: signal.get(k) for k in ("type", "source", "lesson", "scope", "session")},
                   "variant": variant, "scene": {"request": question, "right_steps": [{"tool": "none", "args": {}}]},
                   "teacher_note": prompts.teacher_note(signal), "messages": messages,
                   "tools": request["tools"], "problems": [] if messages else ["incomplete replacement results"],
                   "final_files": {}, "recorded_reply_wrapper": True}
            row["checks"], row["drop"], row["why"] = await check(row, signal, items, reader, lessons)
            # Freeze the validated reply, not an unrelated later regeneration.
            if row["drop"] is None and not row["repair_answer"].get("tool_calls"):
                row["teacher_answer"] = {k: row["repair_answer"][k] for k in ("content", "finished")}
            await asyncio.to_thread(save, store, row)

        await asyncio.gather(*(one(v, cases[i] if i < len(cases) else {}) for i, v in enumerate(numbers)))
        written += len(numbers)
    return written
