import asyncio
import copy
import json

import pytest

from songe.config import Config
from songe.practice import checks, pool
from songe.sleep import prompts

TOOLS = [{"type": "function", "function": {"name": "move_email", "parameters": {
    "type": "object", "properties": {"id": {"type": "string"}, "folder": {"type": "string"}},
    "required": ["id", "folder"]}}}]
SIGNAL = {"id": "a" * 64, "session": "mail", "type": "correction", "source": "user",
          "lesson": "Put newsletters in @reading.", "text": "newsletters go in @reading"}


def action(folder):
    return {"content": "", "finished": True, "reasoned": False,
            "tool_calls": [{"name": "move_email", "arguments": json.dumps({"id": "n4", "folder": folder})}]}


def row():
    messages = [{"role": "user", "content": "Sort the newsletters."}]
    later = messages + [{"role": "assistant", "content": "Checking the inbox."},
                        {"role": "tool", "content": "n4 is a newsletter."}]
    return {"id": SIGNAL["id"] + "#v1", "signal_id": SIGNAL["id"], "variant": 1,
            "scene": {"request": messages[0]["content"], "files": [],
                      "right_steps": [{"tool": "move_email", "args": {}}]},
            "messages": messages, "later": 1, "step_context": later,
            "tools": copy.deepcopy(TOOLS), "teacher_note": SIGNAL["lesson"],
            "walk": {"end": "reached", "actions": [action("@reading")]}}


class Reader:
    def __init__(self):
        self.contexts = []

    async def reply(self, messages, **kwargs):
        self.contexts.append(messages)
        return action("Archive")

    async def ask(self, prompt, *args, **kwargs):
        first = prompt.split("Answer A:\n", 1)[1].split("\n\nAnswer B:", 1)[0]
        return {"follows": "A" if "@reading" in first else "B"}


def test_only_the_checked_final_walk_action_becomes_a_native_target(store, monkeypatch):
    from songe.practice import store as practice

    scene, reader = row(), Reader()
    original = copy.deepcopy(scene)
    result, drop, _ = asyncio.run(checks.check(scene, SIGNAL, [], reader, [], agent_answers=True))
    assert drop is None and result["changes"]
    assert reader.contexts == [scene["step_context"]]
    target = scene["teacher_answer"]
    assert target["finished"] and target["tool_calls"][0]["function"]["name"] == "move_email"
    assert json.loads(target["tool_calls"][0]["function"]["arguments"])["folder"] == "@reading"
    assert scene["walk"] == original["walk"]
    practice.save(store, scene | {"drop": None})
    monkeypatch.setattr(pool, "not_admitted", lambda store: set())
    monkeypatch.setattr(pool, "held_out", lambda *args: False)
    steps = pool.practice_steps(store)
    assert len(steps) == 1 and steps[0]["id"].endswith("#s2")
    assert steps[0]["context"] == scene["step_context"] and steps[0]["teacher_answer"] == target
    scene = row()
    assert asyncio.run(checks.check(scene, SIGNAL, [], Reader(), []))[1] is None
    assert "teacher_answer" not in scene


@pytest.mark.parametrize("problem", ["unfinished", "old metadata", "wrong schema", "not reached"])
def test_unusable_final_targets_are_not_kept(problem):
    scene = row()
    last = scene["walk"]["actions"][-1]
    if problem == "unfinished":
        last["finished"] = False
    elif problem == "old metadata":
        last.pop("finished")
    elif problem == "wrong schema":
        last["tool_calls"][0]["arguments"] = '{}'
    else:
        scene["walk"]["end"] = "not reached in 6 steps"
    assert checks.native_target(scene, last) is None


class ToolTokenizer:
    eos_token_id = 3

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, tokens, **kwargs):
        return ''.join(chr(t) for t in tokens)

    def apply_chat_template(self, messages, *, add_generation_prompt=True, **kwargs):
        text = ''
        for message in messages:
            text += message['role'] + ':' + (message.get('content') or '')
            for call in message.get('tool_calls') or []:
                assert isinstance(call['function']['arguments'], dict)
                text += '<tool_call>' + json.dumps(call['function']) + '</tool_call>'
            text += '\x03\n' if message['role'] == 'assistant' else '\n'
        if add_generation_prompt:
            text += 'assistant:'
        return self.encode(text)


def test_final_actions_render_native_calls_after_logged_string_arguments():
    scene = row()
    target = checks.native_target(scene, scene["walk"]["actions"][-1])
    history = [{"role": "user", "content": "sort mail"},
               {"role": "assistant", **copy.deepcopy(target)},
               {"role": "tool", "tool_call_id": "target-0", "content": "moved"},
               {"role": "user", "content": "and the other newsletter"}]
    original = copy.deepcopy(history)
    step = {"context": history, "tools": TOOLS, "teacher_answer": target}
    tokenizer = ToolTokenizer()
    tokens = prompts.answer_tokens(tokenizer, step, Config(forced_tokens=1024))
    text = tokenizer.decode(tokens)
    assert 'move_email' in text and '@reading' in text and 'and the other' not in text
    assert tokens[-1] == tokenizer.eos_token_id and history == original
    assert len(prompts.answer_tokens(tokenizer, step, Config(forced_tokens=8))) == 8
    target["finished"] = False
    assert tokenizer.eos_token_id not in prompts.answer_tokens(tokenizer, step, Config(forced_tokens=1024))
