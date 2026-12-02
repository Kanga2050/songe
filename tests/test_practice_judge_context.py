import asyncio

from songe.practice.checks import changes


def test_change_judge_sees_source_and_question_after_a_long_excerpt(monkeypatch):
    from songe.practice import checks

    async def answers(*args):
        reply = {"content": "The excerpt does not give that date.", "tool_calls": [],
                 "finished": True, "reasoned": False}
        return reply, reply | {"content": "That date is not in the supplied notes."}

    monkeypatch.setattr(checks, "two_answers", answers)

    class Judge:
        async def ask(self, prompt, *args, **kwargs):
            assert "QUESTION_AT_END" in prompt
            assert "SOURCE_AT_START" in prompt
            return {"follows": "both"}

    row = {"messages": [{"role": "user", "content":
            "SOURCE_AT_START\n" + "Background material. " * 80 + "\nQUESTION_AT_END"}]}
    kept, why, _ = asyncio.run(changes(row, {"text": "Say when the notes do not say.",
                                           "lesson": "Admit missing source information."}, Judge()))
    assert not kept and why["changes"] == ["both", "both"]
