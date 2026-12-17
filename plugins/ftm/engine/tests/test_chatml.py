"""Expected strings below were produced by the real HF Qwen3-1.7B chat template
(apply_chat_template(..., enable_thinking=False)) and are checked byte for byte."""

import pytest

from ftm.chatml import (
    GENERATION_PROMPT,
    OLLAMA_TEMPLATE,
    modelfile_text,
    render_prompt,
    render_with_spans,
    split_prompt_completion,
)
from ftm.spec import SPEC_TEMPLATE, parse_spec_text
from ftm.util import FtmError

S = {"role": "system", "content": "You extract action items. Reply with JSON only."}
U1 = {"role": "user", "content": "notes: bob to fix CI by fri\nalice: review PR"}
A1 = {"role": "assistant", "content": '{"items": [{"task": "Fix CI", "owner": "Bob"}]}'}
U2 = {"role": "user", "content": "and also\n\n  trailing spaces  "}
A2 = {"role": "assistant", "content": "\nsecond answer with leading newline"}
AT = {"role": "assistant", "content": "<think>\nsome reasoning\n</think>\n\nanswer after think"}

SYS = "<|im_start|>system\nYou extract action items. Reply with JSON only.<|im_end|>\n"
USER1 = "<|im_start|>user\nnotes: bob to fix CI by fri\nalice: review PR<|im_end|>\n"
USER2 = "<|im_start|>user\nand also\n\n  trailing spaces  <|im_end|>\n"
GEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
ANS1 = '{"items": [{"task": "Fix CI", "owner": "Bob"}]}<|im_end|>\n'

CASES = [
    ([U1], True, USER1 + GEN),
    ([U1], False, USER1),
    ([S, U1], True, SYS + USER1 + GEN),
    ([S, U1, A1], False, SYS + USER1 + GEN + ANS1),
    ([U1, A1], False, USER1 + GEN + ANS1),
    ([S, U1, A1, U2], True, SYS + USER1 + "<|im_start|>assistant\n" + ANS1 + USER2 + GEN),
    ([S, U1, A1, U2, A2], False,
     SYS + USER1 + "<|im_start|>assistant\n" + ANS1 + USER2 + GEN + "second answer with leading newline<|im_end|>\n"),
    ([U1, AT, U2], True, USER1 + "<|im_start|>assistant\nanswer after think<|im_end|>\n" + USER2 + GEN),
    ([U1, AT], False,
     USER1 + "<|im_start|>assistant\n<think>\nsome reasoning\n</think>\n\nanswer after think<|im_end|>\n"),
    ([{"role": "system", "content": ""}, U1], True, "<|im_start|>system\n<|im_end|>\n" + USER1 + GEN),
]


@pytest.mark.parametrize("messages,agp,expected", CASES)
def test_render_matches_hf_template(messages, agp, expected):
    assert render_prompt(messages, add_generation_prompt=agp) == expected


def test_generation_prompt_constant():
    assert GENERATION_PROMPT == GEN


def test_split_prompt_completion_identity():
    for msgs in ([S, U1, A1], [U1, A1], [S, U1, A1, U2, A2]):
        p, c = split_prompt_completion(msgs)
        assert p.endswith(GEN)
        assert c.endswith("<|im_end|>")
        assert p + c + "\n" == render_prompt(msgs, add_generation_prompt=False)


def test_split_requires_assistant_last():
    with pytest.raises(FtmError):
        split_prompt_completion([U1])


def test_spans_cover_only_assistant_content():
    text, spans = render_with_spans([S, U1, A1, U2, A2])
    assert [text[a:b] for a, b in spans] == [
        '{"items": [{"task": "Fix CI", "owner": "Bob"}]}<|im_end|>',
        "second answer with leading newline<|im_end|>",
    ]


def test_unsupported_role():
    with pytest.raises(FtmError) as e:
        render_prompt([{"role": "tool", "content": "x"}])
    assert e.value.code == "BAD_MESSAGES"


def test_ollama_template_shape():
    assert "/no_think" not in OLLAMA_TEMPLATE
    assert ".Tools" not in OLLAMA_TEMPLATE
    assert OLLAMA_TEMPLATE.count("<think>\n\n</think>\n\n") == 2  # prefill + generation prompt
    assert '"""' not in OLLAMA_TEMPLATE
    assert OLLAMA_TEMPLATE.count("{{") == OLLAMA_TEMPLATE.count("}}")
    opens = sum(OLLAMA_TEMPLATE.count(k) for k in ("{{- if", "{{ if", "{{- range"))
    assert opens == OLLAMA_TEMPLATE.count("end }}")


def test_modelfile_text():
    spec = parse_spec_text(SPEC_TEMPLATE)
    text = modelfile_text("model-q4_k_m.gguf", spec)
    lines = text.splitlines()
    assert lines[0] == "FROM ./model-q4_k_m.gguf"
    assert text.count('TEMPLATE """') == 1
    assert 'PARAMETER stop "<|im_end|>"' in lines
    assert 'PARAMETER stop "<|im_start|>"' in lines
    assert "PARAMETER temperature 0.2" in lines
    assert "PARAMETER top_p 0.8" in lines
    assert "PARAMETER top_k 20" in lines
    assert "PARAMETER num_ctx 4096" in lines
    assert lines[-1].startswith('SYSTEM """You extract action items') and lines[-1].endswith('"""')
    assert text.endswith("\n")


def test_modelfile_generation_overrides_and_no_system():
    spec = parse_spec_text(SPEC_TEMPLATE)
    spec.generation = {**spec.generation, "top_k": 40, "temperature": 0.0}
    spec.system_prompt = ""
    text = modelfile_text("m.gguf", spec)
    assert "PARAMETER top_k 40" in text
    assert "PARAMETER temperature 0.0" in text
    assert "SYSTEM" not in text


def test_modelfile_rejects_bad_inputs():
    spec = parse_spec_text(SPEC_TEMPLATE)
    with pytest.raises(FtmError):
        modelfile_text("dir/m.gguf", spec)
    spec.system_prompt = 'bad """ quotes'
    with pytest.raises(FtmError) as e:
        modelfile_text("m.gguf", spec)
    assert e.value.code == "BAD_SPEC"
