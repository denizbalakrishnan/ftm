"""Qwen3 non-thinking ChatML: one renderer for training, and the identical Ollama TEMPLATE.

`render_prompt` reproduces the Hugging Face Qwen3 chat template (tools omitted) called with
`enable_thinking=False`:

* a system message is rendered only as the first message (data validation forbids others);
* assistant turns before the last user message carry no think block;
* the final assistant turn (or the generation prompt) is prefixed with `<think>\\n\\n</think>\\n\\n`.

`OLLAMA_TEMPLATE` renders the same text from Ollama's `.System` / `.Messages`, so what is
trained is exactly what is served. It never appends `/no_think`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import defaults
from .util import FtmError

IM_START = "<|im_start|>"
IM_END = defaults.EOS_TOKEN  # "<|im_end|>"
THINK_PREFIX = defaults.THINK_PREFIX  # "<think>\n\n</think>\n\n"
GENERATION_PROMPT = f"{IM_START}assistant\n{THINK_PREFIX}"

Message = Mapping[str, Any]


def _content(message: Message) -> str:
    c = message.get("content")
    return c if isinstance(c, str) else ""


def _last_query_index(messages: Sequence[Message]) -> int:
    """Index of the last real user query (HF template's `ns.last_query_index`)."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        c = m.get("content")
        if m.get("role") == "user" and isinstance(c, str) and not (
            c.startswith("<tool_response>") and c.endswith("</tool_response>")
        ):
            return i
    return len(messages) - 1


def _render(messages: Sequence[Message], add_generation_prompt: bool) -> tuple[str, list[tuple[int, int]]]:
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0

    def emit(s: str) -> None:
        nonlocal pos
        parts.append(s)
        pos += len(s)

    if messages and messages[0].get("role") == "system":
        emit(f"{IM_START}system\n{_content(messages[0])}{IM_END}\n")
    last_query = _last_query_index(messages)
    for i, m in enumerate(messages):
        role = m.get("role")
        content = _content(m)
        if role == "system" and i == 0:
            continue  # already rendered above
        if role == "user" or role == "system":
            emit(f"{IM_START}{role}\n{content}{IM_END}\n")
        elif role == "assistant":
            reasoning = m.get("reasoning_content")
            if not isinstance(reasoning, str):
                reasoning = ""
                if "</think>" in content:
                    reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
            is_last = i == len(messages) - 1
            if i > last_query and (is_last or reasoning):
                emit(f"{IM_START}assistant\n<think>\n{reasoning.strip(chr(10))}\n</think>\n\n")
                content = content.lstrip("\n")
            else:
                emit(f"{IM_START}assistant\n")
            start = pos
            emit(content + IM_END)
            spans.append((start, pos))
            emit("\n")
        else:
            raise FtmError("BAD_MESSAGES", f"Unsupported role {role!r} at message {i}",
                           hint="Only system, user and assistant roles are supported (no tools).")
    if add_generation_prompt:
        emit(GENERATION_PROMPT)
    return "".join(parts), spans


def render_prompt(messages: Sequence[Message], add_generation_prompt: bool = True) -> str:
    """Exactly `tokenizer.apply_chat_template(messages, tokenize=False,
    add_generation_prompt=..., enable_thinking=False)` for the Qwen3 template (no tools)."""
    return _render(messages, add_generation_prompt)[0]


def render_with_spans(messages: Sequence[Message]) -> tuple[str, list[tuple[int, int]]]:
    """Full conversation text (no generation prompt) and the character spans that should get
    loss: every assistant turn's content plus its `<|im_end|>` (never the think prefix)."""
    return _render(messages, add_generation_prompt=False)


def split_prompt_completion(messages: Sequence[Message]) -> tuple[str, str]:
    """(prompt, completion) for single-target training: prompt ends with the non-thinking
    generation prompt; completion is the final assistant content + `<|im_end|>`.
    `prompt + completion + "\\n" == render_prompt(messages, add_generation_prompt=False)`."""
    if not messages or messages[-1].get("role") != "assistant":
        raise FtmError("BAD_MESSAGES", "The last message must be the assistant target.",
                       hint="Validate records with ftm.data.normalize_record first.")
    return render_prompt(messages[:-1], True), _content(messages[-1]).lstrip("\n") + IM_END


# ---- Ollama ------------------------------------------------------------------------
# Go text/template. `.System` holds the system message(s) (from the request or the Modelfile
# SYSTEM line); system-role entries in `.Messages` are skipped because `.System` renders them.
# A final assistant message is treated as a prefill (no <|im_end|>), matching how Ollama continues it.
OLLAMA_TEMPLATE = (
    '{{- if .System }}<|im_start|>system\n'
    '{{ .System }}<|im_end|>\n'
    '{{ end }}\n'
    '{{- range $i, $_ := .Messages }}\n'
    '{{- $last := eq (len (slice $.Messages $i)) 1 }}\n'
    '{{- if eq .Role "user" }}<|im_start|>user\n'
    '{{ .Content }}<|im_end|>\n'
    '{{ else if eq .Role "assistant" }}<|im_start|>assistant\n'
    '{{ if $last }}<think>\n\n</think>\n\n{{ end }}{{ .Content }}{{ if not $last }}<|im_end|>\n'
    '{{ end }}\n'
    '{{- end }}\n'
    '{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant\n'
    '<think>\n\n</think>\n\n'
    '{{ end }}\n'
    '{{- end }}'
)


def _param_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v)) if abs(v) >= 1 else repr(v)
    return str(v)


def modelfile_text(gguf_filename: str, spec: Any) -> str:
    """Modelfile for `ollama create` (run from the GGUF's directory: FROM ./<gguf>)."""
    if not gguf_filename or "/" in gguf_filename or "\\" in gguf_filename:
        raise FtmError("BAD_GGUF", f"Expected a bare GGUF filename, got {gguf_filename!r}",
                       hint="Write the Modelfile next to the GGUF and pass only its file name.")
    system = (getattr(spec, "system_prompt", "") or "").strip()
    if '"""' in system:
        raise FtmError("BAD_SPEC", 'system_prompt contains """, which cannot be written into a Modelfile',
                       hint='Remove the triple quotes from system_prompt in spec.yaml.')
    gen = {**defaults.DEFAULT_GENERATION, **defaults.NON_THINKING_SAMPLING,
           **(getattr(spec, "generation", None) or {})}
    lines = [
        f"FROM ./{gguf_filename}",
        f'TEMPLATE """{OLLAMA_TEMPLATE}"""',
        f'PARAMETER stop "{IM_END}"',
        f'PARAMETER stop "{IM_START}"',
    ]
    for key in ("temperature", "top_p", "top_k", "num_ctx"):
        lines.append(f"PARAMETER {key} {_param_value(gen[key])}")
    if system:
        lines.append(f'SYSTEM """{system}"""')
    return "\n".join(lines) + "\n"
