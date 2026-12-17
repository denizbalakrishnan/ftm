"""Tests for ftm.mcp_server: pure tool logic, Ollama error mapping, and the MCP surface (in-memory client)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
import yaml
from mcp import Client, StdioServerParameters

from ftm import defaults
from ftm import mcp_server as ms
from ftm.paths import Paths
from ftm.project import Project, registry_update
from ftm.util import FtmError, read_jsonl, write_json

ENGINE_SRC = Path(ms.__file__).resolve().parent.parent

SPEC = {
    "name": "notes2json",
    "task": "Turn messy meeting notes into a JSON list of action items.",
    "system_prompt": "You extract action items. Reply with JSON only.",
    "input_description": "Free-form meeting notes.",
    "output_description": "JSON object {items: [...]}",
    "output_format": "json",
    "acceptance_criteria": [
        {"id": "AC-001", "description": "Valid JSON", "verify": "check", "metric": "check_pass_rate",
         "threshold": 0.95},
        {"id": "AC-002", "description": "Good quality", "verify": "judge", "metric": "quality", "threshold": 0.7},
    ],
    "generation": {"temperature": 0.3, "max_tokens": 512, "num_ctx": 2048},
}


# ---- fixtures -----------------------------------------------------------------------------------
def make_project(paths: Paths, name: str, spec: dict | None = None, champion_round: int | None = None,
                 state: str = "decided", updated: str | None = None) -> None:
    pp = paths.project(name)
    pp.root.mkdir(parents=True, exist_ok=True)
    pp.spec.write_text(yaml.safe_dump({**(spec or SPEC), "name": name}), encoding="utf-8")
    Project(name=name, state=state, round=champion_round or 0, champion_round=champion_round).save(pp)
    if champion_round is not None:
        metrics = {"round": champion_round, "check_pass_rate": 0.97, "score": 0.81, "quality": 0.66,
                   "win_rate": 0.6, "tokens_per_sec": 31.2, "chosen_quant": "Q6_K",
                   "by_criterion": {"AC-001": {"value": 0.97, "threshold": 0.95, "met": True},
                                    "AC-002": {"value": 0.66, "threshold": 0.7, "met": False}}}
        write_json(pp.round_dir(champion_round) / "metrics.json", metrics)
        registry_update(paths, name, champion=pp.ollama_model(champion_round), latest=pp.ollama_latest,
                        round=champion_round, task=(spec or SPEC)["task"],
                        metrics={k: metrics[k] for k in ("check_pass_rate", "score", "tokens_per_sec")})
        if updated:  # force ordering of "most recently updated"
            reg = json.loads(paths.registry.read_text(encoding="utf-8"))
            reg["projects"][name]["updated"] = updated
            write_json(paths.registry, reg)


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths(tmp_path / "home")


@pytest.fixture
def home(paths: Paths) -> Paths:
    make_project(paths, "notes2json", champion_round=2, updated="2026-12-17T10:00:00Z")
    make_project(paths, "older", champion_round=1, updated="2026-12-16T10:00:00Z")
    make_project(paths, "wip", state="training")
    return paths


class FakeOllama:
    """httpx.MockTransport handler that records /api/chat bodies and answers like Ollama."""

    def __init__(self, content: str = "<think>\n\n</think>\n\n{\"items\": []}", status: int = 200,
                 exc: Exception | None = None):
        self.content, self.status, self.exc = content, status, exc
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.exc:
            raise self.exc
        body = json.loads(request.content)
        self.requests.append({"path": request.url.path, **body})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": f"model '{body['model']}' not found"})
        return httpx.Response(200, json={
            "model": body["model"], "message": {"role": "assistant", "content": self.content},
            "done": True, "eval_count": 64, "eval_duration": 2_000_000_000})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def chat(self) -> ms.ChatClient:
        return ms.MiniOllama(transport=self.transport)


# ---- pure helpers -------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("<think>\n\n</think>\n\nhello", "hello"),
    ("<think>a\nb</think>x<think>c</think> y", "x y"),
    ("answer <think>never closed", "answer"),
    ("reasoning eaten by template</think>\n\nfinal", "final"),
    ("plain", "plain"),
    ("", ""),
])
def test_strip_think(raw: str, expected: str) -> None:
    assert ms.strip_think(raw) == expected


def test_build_options_bounds_and_defaults() -> None:
    opts = ms.build_options({"temperature": 0.5, "max_tokens": 100, "num_ctx": 1024}, None)
    assert opts == {"temperature": 0.5, "top_p": 0.8, "top_k": 20, "num_predict": 100, "num_ctx": 1024}
    assert ms.build_options(None, None)["num_predict"] == defaults.DEFAULT_GENERATION["max_tokens"]
    assert ms.build_options({"max_tokens": 10**6}, None)["num_predict"] == defaults.MCP_MAX_TOKENS
    assert ms.build_options(None, 10**6)["num_predict"] == defaults.MCP_MAX_TOKENS
    assert ms.build_options(None, 7)["num_predict"] == 7


def test_tokens_per_sec() -> None:
    assert ms.tokens_per_sec({"eval_count": 64, "eval_duration": 2_000_000_000}) == 32.0
    assert ms.tokens_per_sec({}) is None
    assert ms.tokens_per_sec({"eval_count": 5, "eval_duration": 0}) is None


# ---- model resolution ---------------------------------------------------------------------------
def test_resolve_model_default_is_most_recent_champion(home: Paths) -> None:
    assert ms.resolve_model(home, None)[:2] == ("notes2json", "ftm-notes2json:latest")
    assert ms.resolve_model(home, "older")[:2] == ("older", "ftm-older:latest")


@pytest.mark.parametrize("project,code", [("wip", "NO_MODEL"), ("nope", "NO_PROJECT"), ("Bad Name!", "BAD_NAME")])
def test_resolve_model_errors(home: Paths, project: str, code: str) -> None:
    with pytest.raises(FtmError) as ei:
        ms.resolve_model(home, project)
    assert ei.value.code == code
    assert ei.value.hint


def test_resolve_model_no_models(paths: Paths) -> None:
    with pytest.raises(FtmError) as ei:
        ms.resolve_model(paths, None)
    assert ei.value.code == "NO_MODELS"
    assert "ftm:start" in ei.value.hint


# ---- ask ----------------------------------------------------------------------------------------
def test_ask_applies_spec_and_logs_usage(home: Paths) -> None:
    fake = FakeOllama()
    res = ms.ask(home, fake.chat, "Notes: Bob ships Friday.")
    assert res["output"] == '{"items": []}'
    assert res["project"] == "notes2json" and res["model"] == "ftm-notes2json:latest"
    assert res["tokens_per_sec"] == 32.0
    assert res["output_id"].startswith("u-") and len(res["output_id"]) == 14
    req = fake.requests[0]
    assert req["path"] == "/api/chat" and req["stream"] is False and "think" not in req
    assert req["messages"] == [{"role": "system", "content": SPEC["system_prompt"]},
                               {"role": "user", "content": "Notes: Bob ships Friday."}]
    assert req["options"] == {"temperature": 0.3, "top_p": 0.8, "top_k": 20, "num_predict": 512, "num_ctx": 2048}
    rows = read_jsonl(home.project("notes2json").usage)
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == {"id", "ts", "project", "model", "prompt", "system", "output", "tokens_per_sec"}
    assert row["id"] == res["output_id"] and row["system"] == SPEC["system_prompt"]
    assert row["output"] == '{"items": []}'


def test_ask_system_override_and_max_tokens(home: Paths) -> None:
    fake = FakeOllama(content="ok")
    ms.ask(home, fake.chat, "hi", project="older", system="", max_tokens=50)
    ms.ask(home, fake.chat, "hi", project="older", system="Be terse.")
    assert fake.requests[0]["messages"][0] == {"role": "system", "content": SPEC["system_prompt"]}
    assert fake.requests[0]["options"]["num_predict"] == 50
    assert fake.requests[1]["messages"][0] == {"role": "system", "content": "Be terse."}
    assert fake.requests[0]["model"] == "ftm-older:latest"


@pytest.mark.parametrize("kwargs", [
    {"prompt": ""},
    {"prompt": "x" * (defaults.MCP_MAX_PROMPT_CHARS + 1)},
    {"prompt": "ok", "system": "s" * (defaults.MCP_MAX_PROMPT_CHARS + 1)},
    {"prompt": "ok", "max_tokens": 0},
    {"prompt": "ok", "max_tokens": defaults.MCP_MAX_TOKENS + 1},
])
def test_ask_rejects_bad_input(home: Paths, kwargs: dict) -> None:
    fake = FakeOllama()
    with pytest.raises(FtmError) as ei:
        ms.ask(home, fake.chat, **kwargs)
    assert ei.value.code == "BAD_INPUT"
    assert not fake.requests


@pytest.mark.parametrize("fake,code,retryable,hint_part", [
    (FakeOllama(exc=httpx.ConnectError("refused")), "OLLAMA_DOWN", True, "ollama serve"),
    (FakeOllama(exc=httpx.ReadTimeout("slow")), "OLLAMA_TIMEOUT", True, "max_tokens"),
    (FakeOllama(status=404), "MODEL_MISSING", False, "ftm export"),
    (FakeOllama(status=500), "OLLAMA_ERROR", True, "retry"),
    (FakeOllama(status=400), "OLLAMA_ERROR", False, "retry"),
])
def test_ollama_errors_map_to_hints(home: Paths, fake: FakeOllama, code: str, retryable: bool,
                                    hint_part: str) -> None:
    with pytest.raises(FtmError) as ei:
        ms.ask(home, fake.chat, "hello")
    assert (ei.value.code, ei.value.retryable) == (code, retryable)
    assert hint_part in ei.value.hint
    assert not home.project("notes2json").usage.exists()  # failed asks are not logged


def test_ask_survives_unwritable_usage_log(home: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise OSError("disk full")
    monkeypatch.setattr(ms, "append_jsonl", boom)
    res = ms.ask(home, FakeOllama(content="fine").chat, "hello")
    assert res["output"] == "fine" and "disk full" in res["warning"]


# ---- list_models / model_info -------------------------------------------------------------------
def test_list_models(home: Paths) -> None:
    res = ms.list_models(home)
    assert [m["project"] for m in res["models"]] == ["notes2json", "older"]
    first = res["models"][0]
    assert first["champion"] == "ftm-notes2json:r002" and first["round"] == 2
    assert first["model"] == "ftm-notes2json:latest" and first["task"] == SPEC["task"]
    assert first["metrics"] == {"check_pass_rate": 0.97, "score": 0.81, "tokens_per_sec": 31.2}
    assert res["in_progress"] == [{"project": "wip", "state": "training", "round": 0}]
    assert res["default_project"] == "notes2json"


def test_list_models_empty(paths: Paths) -> None:
    res = ms.list_models(paths)
    assert res["models"] == [] and res["default_project"] is None and "ftm:start" in res["note"]


def test_model_info(home: Paths) -> None:
    ms.ask(home, FakeOllama().chat, "hello")
    info = ms.model_info(home, "notes2json")
    assert info["round"] == 2 and info["state"] == "decided"
    assert info["metrics"]["win_rate"] == 0.6  # read from rounds/r002/metrics.json, not just the registry
    assert info["acceptance_criteria"][0] == {"id": "AC-001", "description": "Valid JSON",
                                              "metric": "check_pass_rate", "threshold": 0.95,
                                              "value": 0.97, "met": True}
    assert info["acceptance_criteria"][1]["met"] is False
    assert "AC-002" in info["intended_use"] and "project='notes2json'" in info["intended_use"]
    assert info["usage"] == {"asks": 1, "ratings": 0, "mean_rating": None}
    assert info["generation"]["num_ctx"] == 2048


def test_model_info_in_progress_and_unknown(home: Paths) -> None:
    info = ms.model_info(home, "wip")
    assert info["model"] is None and info["round"] is None and "ftm:start" in info["intended_use"]
    with pytest.raises(FtmError) as ei:
        ms.model_info(home, "ghost")
    assert ei.value.code == "NO_PROJECT"


# ---- rate_output --------------------------------------------------------------------------------
def test_rate_output_appends_and_explains(home: Paths) -> None:
    out = ms.ask(home, FakeOllama().chat, "hello", project="older")
    res = ms.rate_output(home, out["output_id"], 2, comment="  missed owner ", correction='{"items": [1]}')
    assert res["recorded"] and res["project"] == "older" and res["model"] == "ftm-older:latest"
    assert "source=feedback" in res["how_it_is_used"]
    rows = read_jsonl(home.project("older").usage_ratings)
    assert len(rows) == 1
    assert set(rows[0]) == {"output_id", "ts", "rating", "comment", "correction"}
    assert rows[0]["comment"] == "missed owner" and rows[0]["rating"] == 2
    low = ms.rate_output(home, out["output_id"], 1)
    assert "correction" in low["how_it_is_used"]
    assert ms.model_info(home, "older")["usage"] == {"asks": 1, "ratings": 2, "mean_rating": 1.5}


def test_rate_output_tolerates_corrupt_usage_lines(home: Paths) -> None:
    out = ms.ask(home, FakeOllama().chat, "hello")
    with open(home.project("notes2json").usage, "a", encoding="utf-8") as f:
        f.write("{not json\n")
    assert ms.rate_output(home, out["output_id"], 5)["recorded"]


@pytest.mark.parametrize("output_id,rating,kwargs,code", [
    ("u-000000000000", 4, {}, "UNKNOWN_OUTPUT"),
    ("x", 0, {}, "BAD_INPUT"),
    ("x", 6, {}, "BAD_INPUT"),
    ("x", True, {}, "BAD_INPUT"),
    ("x", 3, {"comment": "c" * (defaults.MCP_MAX_COMMENT_CHARS + 1)}, "BAD_INPUT"),
])
def test_rate_output_errors(home: Paths, output_id: str, rating: Any, kwargs: dict, code: str) -> None:
    with pytest.raises(FtmError) as ei:
        ms.rate_output(home, output_id, rating, **kwargs)
    assert ei.value.code == code and ei.value.hint


# ---- MCP surface (in-memory client) -------------------------------------------------------------
def run_client(server: Any, fn: Any) -> Any:
    async def go() -> Any:
        async with Client(server) as client:
            return await fn(client)
    return anyio.run(go)


def test_tools_schemas_and_annotations(home: Paths) -> None:
    server = ms.build_server(home, http_transport=FakeOllama().transport)

    async def go(c: Client) -> Any:
        return c.instructions, (await c.list_tools()).tools
    instructions, tools = run_client(server, go)
    assert "ask" in instructions and "rate_output" in instructions and "list_models" in instructions
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {"ask", "list_models", "model_info", "rate_output"}
    for name, read_only in [("ask", False), ("list_models", True), ("model_info", True), ("rate_output", False)]:
        t = by_name[name]
        assert t.title and t.description and t.output_schema
        assert t.annotations.read_only_hint is read_only
        assert t.annotations.destructive_hint is False and t.annotations.open_world_hint is False
    ask_props = by_name["ask"].input_schema["properties"]
    assert by_name["ask"].input_schema["required"] == ["prompt"]
    assert ask_props["prompt"]["maxLength"] == defaults.MCP_MAX_PROMPT_CHARS
    assert ask_props["max_tokens"]["anyOf"][0]["maximum"] == defaults.MCP_MAX_TOKENS
    assert ask_props["project"]["anyOf"][0]["pattern"]
    rate_props = by_name["rate_output"].input_schema["properties"]
    assert (rate_props["rating"]["minimum"], rate_props["rating"]["maximum"]) == (1, 5)
    assert set(by_name["rate_output"].input_schema["required"]) == {"output_id", "rating"}
    assert by_name["model_info"].input_schema["required"] == ["project"]
    assert set(by_name["ask"].output_schema["required"]) >= {"output", "output_id", "model", "tokens_per_sec"}


def test_ask_then_rate_through_mcp(home: Paths) -> None:
    fake = FakeOllama()
    server = ms.build_server(home, http_transport=fake.transport)

    async def go(c: Client) -> Any:
        asked = await c.call_tool("ask", {"prompt": "Notes: Ann to email Bob."})
        rated = await c.call_tool("rate_output", {"output_id": asked.structured_content["output_id"],
                                                  "rating": 5, "comment": "perfect"})
        listed = await c.call_tool("list_models", {})
        info = await c.call_tool("model_info", {"project": "notes2json"})
        return asked, rated, listed, info
    asked, rated, listed, info = run_client(server, go)
    assert not asked.is_error and asked.structured_content["output"] == '{"items": []}'
    assert json.loads(asked.content[0].text)["output_id"] == asked.structured_content["output_id"]
    assert not rated.is_error and rated.structured_content["rating"] == 5
    assert listed.structured_content["default_project"] == "notes2json"
    assert info.structured_content["usage"]["ratings"] == 1
    assert len(fake.requests) == 1


def test_tool_errors_carry_hints(home: Paths, paths: Paths, tmp_path: Path) -> None:
    down = ms.build_server(home, http_transport=FakeOllama(exc=httpx.ConnectError("refused")).transport)
    empty = ms.build_server(Paths(tmp_path / "empty"), http_transport=FakeOllama().transport)

    async def call(c: Client, name: str, args: dict) -> Any:
        return await c.call_tool(name, args)
    r = run_client(down, lambda c: call(c, "ask", {"prompt": "hi"}))
    assert r.is_error and "OLLAMA_DOWN" in r.content[0].text and "ollama serve" in r.content[0].text
    r = run_client(empty, lambda c: call(c, "ask", {"prompt": "hi"}))
    assert r.is_error and "NO_MODELS" in r.content[0].text and "ftm:start" in r.content[0].text
    r = run_client(down, lambda c: call(c, "rate_output", {"output_id": "u-1", "rating": 9}))
    assert r.is_error and "rating" in r.content[0].text
    r = run_client(down, lambda c: call(c, "model_info", {"project": "ghost"}))
    assert r.is_error and "NO_PROJECT" in r.content[0].text
    r = run_client(down, lambda c: call(c, "ask", {"prompt": "x" * (defaults.MCP_MAX_PROMPT_CHARS + 1)}))
    assert r.is_error


def test_stdio_server_process(home: Paths) -> None:
    """`main()` over real stdio: stdout carries only JSON-RPC (logs go to stderr)."""
    env = {**os.environ, "PYTHONPATH": str(ENGINE_SRC), "PYTHONIOENCODING": "utf-8"}
    params = StdioServerParameters(command=sys.executable,
                                   args=["-c", "import sys; from ftm.mcp_server import main; main(sys.argv[1])",
                                         str(home.home)], env=env)

    async def go(c: Client) -> Any:
        names = sorted(t.name for t in (await c.list_tools()).tools)
        listed = await c.call_tool("list_models", {})
        return names, listed
    names, listed = run_client(params, go)
    assert names == ["ask", "list_models", "model_info", "rate_output"]
    assert [m["project"] for m in listed.structured_content["models"]] == ["notes2json", "older"]


@pytest.mark.ollama
def test_real_ollama_missing_model(home: Paths) -> None:
    """Against the local Ollama: an unknown model maps to MODEL_MISSING (not a crash)."""
    reg = json.loads(home.registry.read_text(encoding="utf-8"))
    reg["projects"]["notes2json"]["latest"] = "ftm-does-not-exist-zz:latest"
    write_json(home.registry, reg)
    with pytest.raises(FtmError) as ei:
        ms.ask(home, ms.default_client(), "hello")
    assert ei.value.code == "MODEL_MISSING"


def test_closed_port_is_ollama_down(home: Paths) -> None:
    with pytest.raises(FtmError) as ei:
        ms.ask(home, ms.MiniOllama("http://127.0.0.1:9"), "hello")
    assert ei.value.code == "OLLAMA_DOWN" and ei.value.retryable


# ---- shared-client compatibility (ftm.ollama.OllamaClient, written separately) -------------------
class SharedShapeClient:
    """Mimics the shared OllamaClient.chat shape: flattened content + tokens_per_sec, or raw httpx errors."""

    def __init__(self, exc: Exception | None = None):
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    def chat(self, model: str, messages: list, options: dict, timeout: float | None = None) -> dict:
        self.calls.append({"model": model, "timeout": timeout})
        if self.exc:
            raise self.exc
        return {"content": "<think>\n\n</think>\n\nshared", "tokens_per_sec": 40.04}


def test_chat_once_accepts_shared_client_shape(home: Paths) -> None:
    client = SharedShapeClient()
    res = ms.ask(home, client, "hello")
    assert (res["output"], res["tokens_per_sec"]) == ("shared", 40.0)
    assert client.calls[0]["timeout"] == defaults.MCP_ASK_TIMEOUT_S


def test_chat_once_maps_raw_http_status_errors(home: Paths) -> None:
    req = httpx.Request("POST", "http://x/api/chat")
    err = httpx.HTTPStatusError("nf", request=req, response=httpx.Response(404, json={"error": "nope"}, request=req))
    with pytest.raises(FtmError) as ei:
        ms.ask(home, SharedShapeClient(exc=err), "hello")
    assert ei.value.code == "MODEL_MISSING" and "nope" in ei.value.message


def test_default_client_prefers_shared_module(monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    fake_mod = types.ModuleType("ftm.ollama")
    fake_mod.OllamaClient = SharedShapeClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ftm.ollama", fake_mod)
    assert isinstance(ms.default_client(), SharedShapeClient)
    assert isinstance(ms.default_client(transport=httpx.MockTransport(lambda r: httpx.Response(200))),
                      ms.MiniOllama)
    monkeypatch.setitem(sys.modules, "ftm.ollama", None)  # import fails -> private fallback
    assert isinstance(ms.default_client(), ms.MiniOllama)


def test_ask_without_spec_system_prompt_sends_only_user(paths: Paths) -> None:
    spec = {k: v for k, v in SPEC.items() if k not in ("system_prompt", "generation")}
    make_project(paths, "plain", spec=spec, champion_round=1)
    fake = FakeOllama(content="hi")
    res = ms.ask(paths, fake.chat, "hello")
    assert fake.requests[0]["messages"] == [{"role": "user", "content": "hello"}]
    assert fake.requests[0]["options"]["num_predict"] == defaults.DEFAULT_GENERATION["max_tokens"]
    assert read_jsonl(paths.project("plain").usage)[0]["system"] is None and res["project"] == "plain"


# ---- review additions ---------------------------------------------------------------------------
def test_context_warning() -> None:
    opts = {"num_ctx": 4096, "num_predict": 768}
    assert ms.context_warning("short", "sys", opts) is None
    w = ms.context_warning("x" * 20000, None, opts)
    assert w and "4096-token context" in w


def test_ask_warns_when_prompt_may_not_fit_context(home: Paths) -> None:
    res = ms.ask(home, FakeOllama(content="ok").chat, "word " * 2000)  # ~2857 tokens + 512 > 2048
    assert res["output"] == "ok" and "context" in res["warning"]
    assert read_jsonl(home.project("notes2json").usage)  # still logged


def test_rate_output_unwritable_log_is_a_hinted_error(home: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    res = ms.ask(home, FakeOllama(content="fine").chat, "hello")

    def boom(*_a: Any, **_k: Any) -> None:
        raise OSError("disk full")
    monkeypatch.setattr(ms, "append_jsonl", boom)
    with pytest.raises(FtmError) as ei:
        ms.rate_output(home, res["output_id"], 4)
    assert ei.value.code == "LOG_WRITE" and ei.value.retryable and "writable" in ei.value.hint


def test_json_text_arguments_survive_mcp_validation(home: Paths) -> None:
    """The SDK json.loads string args not annotated as plain `str`: JSON corrections must stay strings."""
    fake = FakeOllama()
    server = ms.build_server(home, http_transport=fake.transport)
    correction = '{"items": [{"task": "email Bob", "owner": "Ann"}]}'

    async def go(c: Client) -> Any:
        asked = await c.call_tool("ask", {"prompt": '{"notes": "Ann to email Bob"}', "system": '["json"]'})
        rated = await c.call_tool("rate_output", {"output_id": asked.structured_content["output_id"],
                                                  "rating": 2, "comment": "[wrong owner]",
                                                  "correction": correction})
        nulls = await c.call_tool("rate_output", {"output_id": asked.structured_content["output_id"],
                                                  "rating": 3, "comment": None, "correction": None})
        return asked, rated, nulls
    asked, rated, nulls = run_client(server, go)
    assert not asked.is_error and fake.requests[0]["messages"][0]["content"] == '["json"]'
    assert not rated.is_error, rated.content[0].text
    assert not nulls.is_error, nulls.content[0].text
    rows = read_jsonl(home.project("notes2json").usage_ratings)
    assert rows[0]["correction"] == correction and rows[0]["comment"] == "[wrong owner]"
    assert rows[1]["correction"] is None and rows[1]["comment"] is None
    from ftm.data import usage_corrections
    fb, problems = usage_corrections(home.project("notes2json"))
    assert not problems and fb[0]["messages"][-1] == {"role": "assistant", "content": correction}
