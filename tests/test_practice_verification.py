import asyncio

from songe.practice.checks import changes


class Reader:
    def __init__(self, status):
        self.status, self.replies = status, []

    async def reply(self, messages, **kwargs):
        self.replies.append(messages)
        return {"content": "The supplied notes do not give that date.", "tool_calls": [],
                "finished": True, "reasoned": False}

    async def ask(self, prompt, schema, name, **kwargs):
        assert name == "practice_error"
        return {"status": self.status, "why": "Already acknowledges the gap", "evidence": ""}


def test_already_correct_probe_does_not_request_teacher_or_train():
    reader = Reader("follows")
    row = {"messages": [{"role": "user", "content": "Notes: a review took place. When did they sign?"}],
           "teacher_note": "Admit absent source facts."}
    result = asyncio.run(changes(row, {"lesson": "Acknowledge absent source facts.", "verify_errors": True}, reader))
    assert not result[0] and len(reader.replies) == 1
    assert row["verification"]["status"] == "follows"
    assert "repair_answer" not in row


def test_ambiguous_probe_cannot_request_a_teacher_or_train():
    reader = Reader("unclear")
    row = {"messages": [{"role": "user", "content": "When was it?"}], "teacher_note": "Admit absent facts."}
    assert not asyncio.run(changes(row, {"lesson": "Admit absent facts.", "verify_errors": True}, reader))[0]
    assert len(reader.replies) == 1
