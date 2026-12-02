from songe.practice.reply_cases import eligible, render


def test_reply_cases_preserve_the_real_tool_wrapper_and_replace_only_case_data():
    request = {"tools": [{"type": "function", "function": {"name": "read_mail"}}], "messages": [
        {"role": "system", "content": "Help with mail."},
        {"role": "user", "content": "old task"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "summarize the original thread"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "function": {
            "name": "read_mail", "arguments": '{"id":"mail-1"}'}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "original body"}]}
    assert eligible(request, {"kind": "style"})
    messages = render(request, "what did the supplier change?", ["From: supplier\nPrice revised to 700."])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2:] == [request["messages"][-2], request["messages"][-1] | {
        "content": "From: supplier\nPrice revised to 700."}]
    assert messages[1]["content"] == "what did the supplier change?"
    assert request["messages"][-1]["content"] == "original body"
    assert render(request, "new task", []) == []
    assert not eligible(request, {"kind": "one_off"})
