from types import SimpleNamespace

from songe.sleep.evaluate import evaluate, health

TEXT = {0: "", 1: "same four words again " * 8, 2: "An ordinary answer.",
        3: '{"name":"read","arguments":{"path":"a.txt"}}'}
TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def model(config, *, decoder=True):
    calls = []
    result = SimpleNamespace(config=config, tokenizer=SimpleNamespace(chat_template=""),
                             check=lambda: None, calls=calls, scores=[])

    def sample(prompt, seed, **kwargs):
        calls.append((prompt, seed))
        return [prompt[0]], TEXT[prompt[0]], None

    def kl(*args, **kwargs):
        result.scores.append(kwargs.get("hindsight", False))
        return 0.25

    result.sample, result.kl_from = sample, kl
    if decoder:
        result.sample_text = lambda tokens: TEXT[tokens[0]]
    return result


def refs():
    return [{"id": str(i), "conversation": str(i), "prompt": [i], "teacher": [i, 9],
             "y": [i], "tools": TOOLS if i == 3 else [], "tool_step": i == 3}
            for i in range(4)]


def test_original_base_health_uses_its_saved_answer_including_empty_and_tool_calls(config):
    base = model(config)
    rows = evaluate(base, base, refs(), refs()[:1], identical=True)
    # A real first Dream already sampled these four answers as references.
    # Repeating them for the base's health adds four full generations.
    assert base.calls == []
    assert base.scores == [True] * 4  # the teacher's loss is still measured
    for ref, row in zip(refs(), rows, strict=True):
        expected = health(TEXT[ref["y"][0]], base.tokenizer, ref["tools"], ref["tool_step"])
        assert row == {"id": ref["id"], "conversation": ref["conversation"], "drift": 0.0,
                       "kl": 0.25, "tool_step": ref["tool_step"],
                       **{k: v for k, v in expected.items() if k != "calls"}}
    assert rows[0]["empty"] == 1 and rows[1]["repetition"] > 0.5
    assert rows[3]["tool_valid"] == 1


def test_an_adapted_version_still_writes_its_own_health_answers(config):
    base, candidate = model(config), model(config)
    evaluate(base, candidate, refs(), refs()[:1])
    assert candidate.calls == [([i], 7613) for i in range(4)]


def test_a_backend_without_exact_sample_decoding_keeps_the_existing_path(config):
    base = model(config, decoder=False)
    evaluate(base, base, refs(), refs()[:1], identical=True)
    assert base.calls == [([i], 7613) for i in range(4)]


def test_torch_decodes_cached_samples_like_its_sampling_path():
    from songe.backends.torch import TorchBackend

    def decode(tokens, *, skip_special_tokens):
        assert tokens == [7, 8] and skip_special_tokens is True
        return "visible answer"

    backend = SimpleNamespace(tokenizer=SimpleNamespace(decode=decode))
    assert TorchBackend.sample_text(backend, [7, 8]) == "visible answer"
