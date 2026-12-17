"""ftm.ollama: OllamaClient against httpx.MockTransport, CLI wrappers and the llama.cpp tag lookup."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from ftm import defaults, ollama
from ftm.ollama import OllamaClient
from ftm.paths import Paths
from ftm.util import FtmError, read_json

CHAT_RESP = {"model": "m", "message": {"role": "assistant", "content": "hi there"}, "done": True,
             "eval_count": 50, "eval_duration": 2_000_000_000, "prompt_eval_count": 12,
             "total_duration": 3_000_000_000, "load_duration": 500_000_000}


def make_client(handler: Callable[[httpx.Request], httpx.Response], seen: list | None = None) -> OllamaClient:
    def wrapped(req: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append((req.method, req.url.path, json.loads(req.content) if req.content else None))
        return handler(req)
    return OllamaClient("http://ollama.test:11434", transport=httpx.MockTransport(wrapped))


def ok(body: Any) -> Callable[[httpx.Request], httpx.Response]:
    return lambda req: httpx.Response(200, json=body)


# ---- construction -----------------------------------------------------------------------------
@pytest.mark.parametrize("env, expected", [
    (None, defaults.OLLAMA_URL),
    ("", defaults.OLLAMA_URL),
    ("0.0.0.0", "http://127.0.0.1:11434"),
    ("myhost:1234", "http://myhost:1234"),
    ("https://example.org", "https://example.org:443"),
])
def test_url_from_ollama_host(monkeypatch, env, expected):
    if env is None:
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_HOST", env)
    assert OllamaClient().url == expected


def test_explicit_url_wins(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "elsewhere:1")
    assert OllamaClient("http://x:2/").url == "http://x:2"


# ---- metadata -----------------------------------------------------------------------------------
def test_version_list_ps_show():
    def handler(req: httpx.Request) -> httpx.Response:
        return {
            "/api/version": httpx.Response(200, json={"version": "0.40.22"}),
            "/api/tags": httpx.Response(200, json={"models": [{"name": "a:latest"}, {"name": "ftm-x:r001"}]}),
            "/api/ps": httpx.Response(200, json={"models": [{"name": "a:latest", "size": 10, "size_vram": 10}]}),
            "/api/show": httpx.Response(200, json={"template": "T", "parameters": "p"}),
        }[req.url.path]
    c = make_client(handler)
    assert c.version() == "0.40.22"
    assert c.is_running()
    assert [m["name"] for m in c.list_models()] == ["a:latest", "ftm-x:r001"]
    assert c.ps()[0]["size_vram"] == 10
    assert c.show("a")["template"] == "T"
    assert c.has_model("a") and c.has_model("ftm-x:r001") and not c.has_model("ftm-x:r002")


def test_connect_error_is_ollama_down():
    def handler(req):
        raise httpx.ConnectError("refused", request=req)
    c = make_client(handler)
    assert c.is_running() is False
    with pytest.raises(FtmError) as e:
        c.version()
    assert e.value.code == "OLLAMA_DOWN" and e.value.retryable and "ollama serve" in e.value.hint


def test_timeout_is_ollama_timeout():
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)
    with pytest.raises(FtmError) as e:
        make_client(handler).chat("m", [{"role": "user", "content": "x"}])
    assert e.value.code == "OLLAMA_TIMEOUT" and e.value.retryable


def test_404_is_model_missing_and_5xx_retryable():
    c404 = make_client(lambda r: httpx.Response(404, json={"error": "model 'zz' not found"}))
    with pytest.raises(FtmError) as e:
        c404.chat("zz", [])
    assert e.value.code == "MODEL_MISSING" and "zz" in e.value.message
    c500 = make_client(lambda r: httpx.Response(500, json={"error": "out of memory"}))
    with pytest.raises(FtmError) as e:
        c500.chat("m", [])
    assert e.value.code == "OLLAMA_ERROR" and e.value.retryable and "out of memory" in e.value.message
    c400 = make_client(lambda r: httpx.Response(400, json={"error": "bad"}))
    with pytest.raises(FtmError) as e:
        c400.chat("m", [])
    assert not e.value.retryable


def test_non_json_is_ollama_error():
    c = make_client(lambda r: httpx.Response(200, text="<html>proxy</html>"))
    with pytest.raises(FtmError) as e:
        c.version()
    assert e.value.code == "OLLAMA_ERROR"


# ---- generation -----------------------------------------------------------------------------------
def test_chat_body_and_stats():
    seen: list = []
    c = make_client(ok(CHAT_RESP), seen)
    msgs = [{"role": "user", "content": "hello"}]
    r = c.chat("m", msgs, {"temperature": 0}, keep_alive="5m", timeout=10)
    method, path, body = seen[0]
    assert (method, path) == ("POST", "/api/chat")
    assert body == {"model": "m", "messages": msgs, "stream": False, "options": {"temperature": 0},
                    "keep_alive": "5m"}
    assert "think" not in body  # the Modelfile TEMPLATE handles non-thinking
    assert r["content"] == "hi there" and r["tokens_per_sec"] == 25.0
    assert r["eval_count"] == 50 and r["prompt_eval_count"] == 12 and r["total_duration"] == 3_000_000_000


def test_chat_missing_counts_default_to_zero():
    c = make_client(ok({"message": {"content": "x"}}))
    r = c.chat("m", [])
    assert r["tokens_per_sec"] is None and r["eval_count"] == 0 and r["eval_duration"] == 0


def test_chat_bad_shape():
    with pytest.raises(FtmError) as e:
        make_client(ok({"nope": 1})).chat("m", [])
    assert e.value.code == "OLLAMA_ERROR"


def test_generate_raw_sends_raw_prompt():
    seen: list = []
    c = make_client(ok({"response": "raw out", "eval_count": 10, "eval_duration": 1_000_000_000}), seen)
    r = c.generate_raw("m", "<|im_start|>user\nhi<|im_end|>\n", {"seed": 1})
    _, path, body = seen[0]
    assert path == "/api/generate" and body["raw"] is True and body["stream"] is False
    assert body["prompt"].startswith("<|im_start|>user") and body["options"] == {"seed": 1}
    assert r["content"] == "raw out" and r["tokens_per_sec"] == 10.0


# ---- management -----------------------------------------------------------------------------------
def test_copy_delete_unload():
    seen: list = []
    c = make_client(ok({}), seen)
    c.copy("a:r1", "a:latest")
    assert c.delete("a:r1") is True
    assert c.unload("a:r1") is True
    assert seen[0] == ("POST", "/api/copy", {"source": "a:r1", "destination": "a:latest"})
    assert seen[1] == ("DELETE", "/api/delete", {"model": "a:r1"})
    assert seen[2] == ("POST", "/api/generate", {"model": "a:r1", "keep_alive": 0})


def test_delete_and_unload_missing_return_false_copy_missing_raises():
    c = make_client(lambda r: httpx.Response(404, json={"error": "not found"}))
    assert c.delete("gone") is False
    assert c.unload("gone") is False
    with pytest.raises(FtmError) as e:
        c.copy("gone", "x")
    assert e.value.code == "MODEL_MISSING"


def test_bench_warmup_runs_and_ps():
    seen: list = []
    speeds = iter([None, 20.0, 30.0])

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [
                {"name": "other:latest", "size": 1, "size_vram": 0},
                {"name": "ftm-x:r000-tmp-q8_0", "size": 2_000, "size_vram": 2_000, "context_length": 4096}]})
        tps = next(speeds)
        body = {"message": {"content": "x"}, "load_duration": 1_500_000_000}
        if tps:
            body.update(eval_count=int(tps * 2), eval_duration=2_000_000_000)
        return httpx.Response(200, json=body)
    r = make_client(handler, seen).bench("ftm-x:r000-tmp-q8_0", runs=2)
    assert r["tokens_per_sec"] == 25.0 and r["runs"] == [20.0, 30.0]
    assert r["fully_on_gpu"] is True and r["size_vram"] == 2000 and r["load_seconds"] == 1.5
    warm, run1 = seen[0][2], seen[1][2]
    assert warm["options"]["num_predict"] == 1
    assert run1["options"]["num_predict"] == defaults.BENCH_GEN_TOKENS and run1["options"]["temperature"] == 0
    assert run1["messages"] == [{"role": "user", "content": defaults.BENCH_PROMPT}]


def test_bench_partial_offload_not_fully_on_gpu():
    def handler(req):
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "m:latest", "size": 100, "size_vram": 60}]})
        return httpx.Response(200, json=CHAT_RESP)
    r = make_client(handler).bench("m", runs=1)
    assert r["fully_on_gpu"] is False and r["tokens_per_sec"] == 25.0


# ---- pure helpers ---------------------------------------------------------------------------------
def test_model_key_and_ps_entry():
    assert ollama.model_key("a") == "a:latest" and ollama.model_key("a:b") == "a:b"
    assert ollama.model_key("reg.io:5000/ns/a") == "reg.io:5000/ns/a:latest"
    assert ollama.ps_entry([{"model": "a:latest"}], "a") == {"model": "a:latest"}
    assert ollama.ps_entry([], "a") is None


def test_clean_cli_output_strips_ansi_and_spinners():
    raw = "\x1b[?25lgathering model components ⠋ \x1b[K\rgathering model components ⠙ \r" \
          "copying file sha256:abc 100%\nError: invalid file magic\n"
    out = ollama.clean_cli_output(raw)
    assert "\x1b" not in out and "⠋" not in out
    assert out.splitlines() == ["gathering model components", "copying file sha256:abc 100%",
                                "Error: invalid file magic"]


@pytest.mark.parametrize("text, needle", [
    ("Error: write /blobs: There is not enough space on the disk.", "full"),
    ("Error: unsupported model architecture", "Update Ollama"),
    ("Error: could not connect to ollama app", "Start Ollama"),
    ("Error: something odd", "quoted Ollama output"),
])
def test_create_hint(text, needle):
    assert needle in ollama.create_hint(text)


# ---- ollama create ----------------------------------------------------------------------------------
def test_create_model_runs_cli(monkeypatch, tmp_path):
    calls: list = []

    def fake_run(argv, **kw):
        calls.append((argv, kw))
        return subprocess.CompletedProcess(argv, 0, stdout="\x1b[Kusing existing layer\nsuccess\n", stderr="")
    monkeypatch.setattr(ollama.subprocess, "run", fake_run)
    mf = tmp_path / "Modelfile"
    mf.write_text("FROM ./m.gguf\n")
    out = make_client(ok({})).create_model("ftm-x:r001", mf, exe=Path("/bin/ollama"))
    argv, kw = calls[0]
    assert argv == [str(Path("/bin/ollama")), "create", "ftm-x:r001", "-f", str(mf.resolve())]
    assert kw["cwd"] == str(tmp_path.resolve()) and kw["env"]["OLLAMA_HOST"] == "http://ollama.test:11434"
    assert "shell" not in kw and out.endswith("success")


def test_create_model_failure_quotes_output(monkeypatch, tmp_path):
    monkeypatch.setattr(ollama.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(
        argv, 1, stdout="", stderr="Error: unsupported model architecture \"foo\"\n"))
    with pytest.raises(FtmError) as e:
        make_client(ok({})).create_model("n", tmp_path / "Modelfile", exe=Path("ollama"))
    assert e.value.code == "OLLAMA_CREATE" and 'unsupported model architecture "foo"' in e.value.message
    assert "Update Ollama" in e.value.hint


def test_create_model_without_ollama(monkeypatch, tmp_path):
    monkeypatch.setattr(ollama, "find_ollama_exe", lambda: None)
    with pytest.raises(FtmError) as e:
        make_client(ok({})).create_model("n", tmp_path / "Modelfile")
    assert e.value.code == "NO_OLLAMA"


def test_create_model_timeout(monkeypatch, tmp_path):
    def boom(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 1)
    monkeypatch.setattr(ollama.subprocess, "run", boom)
    with pytest.raises(FtmError) as e:
        make_client(ok({})).create_model("n", tmp_path / "Modelfile", exe=Path("ollama"), timeout=1)
    assert e.value.code == "OLLAMA_CREATE" and e.value.retryable


def test_find_quantizer_probes_file(monkeypatch, tmp_path):
    exe = tmp_path / "ollama.exe"
    exe.write_text("")
    q = tmp_path / "lib" / "ollama" / "llama-quantize.exe"
    q.parent.mkdir(parents=True)
    monkeypatch.setattr(ollama, "find_ollama_exe", lambda: exe)
    assert ollama.find_quantizer() is None
    q.write_text("")
    assert ollama.find_quantizer() == q


# ---- llama.cpp tag ------------------------------------------------------------------------------------
def test_llama_cpp_tag_fetch_and_cache(tmp_path):
    paths = Paths(tmp_path)
    hits: list[str] = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, text="b13085\n")
    t = httpx.MockTransport(handler)
    assert ollama.llama_cpp_tag("0.40.22", paths, transport=t) == "b13085"
    assert hits == ["https://raw.githubusercontent.com/ollama/ollama/v0.40.22/LLAMA_CPP_VERSION"]
    assert read_json(paths.tools / "llama_cpp_tag.json")["0.40.22"]["tag"] == "b13085"
    assert ollama.llama_cpp_tag("v0.40.22", paths, transport=t) == "b13085"
    assert len(hits) == 1  # served from the cache


def test_llama_cpp_tag_fallbacks(tmp_path):
    paths = Paths(tmp_path)

    def offline(req):
        raise httpx.ConnectError("offline", request=req)
    fb = defaults.LLAMA_CPP_FALLBACK_TAG
    assert ollama.llama_cpp_tag("0.40.22", paths, transport=httpx.MockTransport(offline)) == fb
    assert not (paths.tools / "llama_cpp_tag.json").exists()  # fallback is never cached
    assert ollama.llama_cpp_tag("0.1.0", paths, transport=httpx.MockTransport(lambda r: httpx.Response(404))) == fb
    garbage = httpx.MockTransport(lambda r: httpx.Response(200, text="<html>"))
    assert ollama.llama_cpp_tag("0.1.0", paths, transport=garbage) == fb
    assert ollama.llama_cpp_tag(None, paths) == fb
    assert ollama.llama_cpp_tag("not-a-version", paths) == fb


def test_tokens_per_sec():
    assert ollama.tokens_per_sec({"eval_count": 30, "eval_duration": 1_500_000_000}) == 20.0
    assert ollama.tokens_per_sec({"eval_count": 0, "eval_duration": 5}) is None
    assert ollama.tokens_per_sec({}) is None


# ---- review additions ------------------------------------------------------------------------------
def test_unexpanded_plugin_placeholder_means_unset(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "${user_config.ollama_url}")
    assert OllamaClient().url == defaults.OLLAMA_URL


def test_llama_cpp_tag_corrupt_cache_is_refetched(tmp_path):
    paths = Paths(tmp_path)
    paths.tools.mkdir(parents=True)
    (paths.tools / "llama_cpp_tag.json").write_text("{not json", encoding="utf-8")
    t = httpx.MockTransport(lambda r: httpx.Response(200, text="b13085\n"))
    assert ollama.llama_cpp_tag("0.40.22", paths, transport=t) == "b13085"
    assert read_json(paths.tools / "llama_cpp_tag.json")["0.40.22"]["tag"] == "b13085"


def test_release_vram_unloads_only_ftm_models():
    seen: list = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "ftm-a:r001"}, {"name": "llama3:latest"}]})
        return httpx.Response(200, json={})
    c = make_client(handler, seen)
    assert c.release_vram() == ["ftm-a:r001"]
    assert ("POST", "/api/generate", {"model": "ftm-a:r001", "keep_alive": 0}) in seen
    assert not any(s[2] and s[2].get("model") == "llama3:latest" for s in seen)
    assert c.release_vram(prefix=None) == ["ftm-a:r001", "llama3:latest"]


def test_release_vram_never_raises_when_ollama_is_down():
    def down(req):
        raise httpx.ConnectError("refused", request=req)
    assert make_client(down).release_vram() == []


def test_missing_round_model_hint_says_reexport():
    """Review state#1: a removed round model is rebuilt with `ftm export --reexport` (plain export is WRONG_STATE)."""
    c404 = make_client(lambda r: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(FtmError) as e:
        c404.copy("ftm-notes:r003", "ftm-notes:latest")
    assert e.value.code == "MODEL_MISSING"
    assert "ftm export --reexport --round 3 --project notes" in e.value.hint
    assert e.value.next_actions == ["ftm export --reexport --round 3 --project notes"]
    with pytest.raises(FtmError) as e:
        c404.chat("llama3", [])
    assert "ftm export --reexport" in e.value.hint and e.value.next_actions == []
    assert ollama.missing_model_actions("ftm-notes:r003-tmp-q8_0") is None  # export temp models are not rounds
