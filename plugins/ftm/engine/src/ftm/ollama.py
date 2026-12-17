"""Ollama access shared by export, eval, decide and the MCP server (ARCHITECTURE §1, §2).

Light env only (httpx + stdlib). `OllamaClient` wraps the local HTTP API; every expected failure
becomes an `FtmError` whose code callers already classify:

* `OLLAMA_DOWN`    - nothing answers at the URL (retryable)
* `OLLAMA_TIMEOUT` - the server did not answer in time (retryable)
* `MODEL_MISSING`  - HTTP 404 for a model
* `OLLAMA_ERROR`   - any other HTTP / protocol failure (retryable for 5xx)
* `OLLAMA_CREATE`  - `ollama create` exited non-zero (its output is quoted verbatim)
* `NO_OLLAMA`      - the `ollama` executable is not installed

`chat` never sends `think`: the ftm Modelfile TEMPLATE pre-fills the empty think block, so the
served prompt is exactly `ftm.chatml.render_prompt(messages)`.
"""

from __future__ import annotations

import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from . import defaults
from .hardware import find_ollama, normalize_ollama_host
from .hardware import find_quantizer as _find_quantizer_for
from .paths import Paths, clean_setting
from .util import FtmError, log, now_iso, read_json, write_json

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_TAG_RE = re.compile(r"^b\d{3,6}$")


# ---- pure helpers -----------------------------------------------------------------------------
def tokens_per_sec(resp: dict[str, Any]) -> float | None:
    """eval_count / eval_duration (ns) of an Ollama response; None when not reported."""
    count, dur_ns = resp.get("eval_count"), resp.get("eval_duration")
    if not count or not dur_ns:
        return None
    return round(float(count) / (float(dur_ns) / 1e9), 2)


def model_key(name: str) -> str:
    """Ollama treats `x` and `x:latest` as the same model."""
    name = (name or "").strip()
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def clean_cli_output(text: str, max_lines: int = 25) -> str:
    """`ollama create` output without ANSI codes, spinners and repeated progress lines."""
    text = _ANSI_RE.sub("", text or "").replace("\r", "\n")
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip(_SPINNER).strip()
        if line and (not lines or lines[-1] != line):
            lines.append(line)
    return "\n".join(lines[-max_lines:])


def create_hint(output: str) -> str:
    low = output.lower()
    if "no space" in low or "not enough space" in low or ("disk" in low and "full" in low):
        return "The disk holding Ollama's models is full. Free space (e.g. `ftm prune`, `ollama rm <old>`) and retry."
    if "unsupported" in low or "unknown model architecture" in low or "unknown architecture" in low:
        return ("This Ollama cannot load the GGUF's architecture/quant. Update Ollama "
                "(https://ollama.com/download), then retry the export.")
    if "could not connect" in low or "connection refused" in low or "server not responding" in low:
        return "The `ollama` CLI could not reach the server. Start Ollama (app or `ollama serve`) and retry."
    if ("invalid" in low and "modelfile" in low) or "command must be one of" in low:
        return "The Modelfile was rejected; this is an ftm bug - report it with the job log."
    return "Read the quoted Ollama output above; fix the cause (often disk space or an outdated Ollama) and retry."


_ROUND_MODEL_RE = re.compile(rf"^{re.escape(defaults.OLLAMA_MODEL_PREFIX)}(?P<project>.+):r(?P<round>\d{{3,}})$")


def reexport_command(project: str | None, rnd: int | None) -> str:
    """The command that rebuilds a removed round model (state exported or later; results kept)."""
    parts = ["ftm export --reexport"]
    if rnd is not None:
        parts.append(f"--round {int(rnd)}")
    if project:
        parts.append(f"--project {project}")
    return " ".join(parts)


def missing_model_hint(model: str | None) -> str:
    """MODEL_MISSING hint. A round model (`ftm-<p>:rNNN`) only exists after its export, so it is rebuilt with
    `ftm export --reexport` (plain `ftm export` needs state `trained` and returns WRONG_STATE later)."""
    m = _ROUND_MODEL_RE.match(model or "")
    if m:
        return (f"`ollama list` shows the installed models. Round {int(m['round'])}'s model was removed after its "
                f"export: rebuild it with `{reexport_command(m['project'], int(m['round']))}` (keeps the round's "
                "eval/judge/rating results), then retry.")
    return ("`ollama list` shows the installed models. A removed model of the project's CURRENT round is "
            "rebuilt with `ftm export --reexport` (state exported or later); models of older rounds cannot be "
            "rebuilt, the next accepted round recreates the champion.")


def missing_model_actions(model: str | None) -> list[str] | None:
    m = _ROUND_MODEL_RE.match(model or "")
    return [reexport_command(m["project"], int(m["round"]))] if m else None


def ps_entry(models: list[dict[str, Any]], model: str) -> dict[str, Any] | None:
    key = model_key(model)
    for m in models or []:
        if model_key(str(m.get("name") or m.get("model") or "")) == key:
            return m
    return None


def parse_tag(text: str) -> str | None:
    tag = (text or "").strip()
    return tag if _TAG_RE.match(tag) else None


# ---- executables --------------------------------------------------------------------------------
def find_ollama_exe() -> Path | None:
    """The `ollama` CLI (PATH first, then the standard install locations)."""
    return find_ollama()


def find_quantizer() -> Path | None:
    """Ollama's bundled `llama-quantize`, found by probing the file (its `--help` exits 1 even when fine)."""
    return _find_quantizer_for(find_ollama_exe())


def _error_text(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
    except ValueError:
        pass
    return (resp.text or "").strip()[:300]


# ---- client -------------------------------------------------------------------------------------
class OllamaClient:
    """Thin, typed wrapper over the Ollama HTTP API. `transport` is for tests (httpx.MockTransport)."""

    def __init__(self, url: str | None = None, transport: httpx.BaseTransport | None = None,
                 timeout: float = defaults.OLLAMA_HTTP_TIMEOUT_S):
        url = (url or "").strip()
        # clean_setting: an unexpanded plugin placeholder (`${user_config.ollama_url}`) means unset
        self.url = url.rstrip("/") if url else normalize_ollama_host(clean_setting(os.environ.get("OLLAMA_HOST")))
        self.transport = transport
        self.timeout = timeout

    # ---- transport ----------------------------------------------------------------------------
    def _request(self, method: str, path: str, body: dict[str, Any] | None = None,
                 timeout: float | None = None, model: str | None = None) -> dict[str, Any]:
        try:
            with httpx.Client(base_url=self.url, transport=self.transport, trust_env=False,
                              timeout=timeout or self.timeout) as c:
                r = c.request(method, path, json=body)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise FtmError("OLLAMA_DOWN", f"Ollama is not reachable at {self.url} ({type(e).__name__}).",
                           hint="Start Ollama (open the Ollama app or run `ollama serve`); if OLLAMA_HOST is set, "
                                "check it. Then retry.", retryable=True) from e
        except httpx.TimeoutException as e:
            raise FtmError("OLLAMA_TIMEOUT", f"Ollama did not answer {method} {path} within "
                           f"{timeout or self.timeout:.0f}s.",
                           hint="The model may still be loading or the GPU is busy (`ollama ps`); retry, or close "
                                "other GPU programs.", retryable=True) from e
        except httpx.HTTPError as e:
            raise FtmError("OLLAMA_ERROR", f"Ollama request {method} {path} failed: {e}",
                           hint="Check that Ollama is healthy (`ollama ps`), then retry.", retryable=True) from e
        if r.status_code == 404:
            what = f"model {model}" if model else path
            raise FtmError("MODEL_MISSING", f"Ollama has no {what} ({_error_text(r)}).",
                           hint=missing_model_hint(model), next_actions=missing_model_actions(model))
        if r.status_code >= 400:
            raise FtmError("OLLAMA_ERROR", f"Ollama {method} {path} returned HTTP {r.status_code}: {_error_text(r)}",
                           hint="Usually memory pressure (another model or program holds the GPU/RAM) or a bad "
                                "request; check `ollama ps`, close other GPU programs and retry.",
                           retryable=r.status_code >= 500)
        if not r.content:
            return {}
        try:
            data = r.json()
        except ValueError as e:
            raise FtmError("OLLAMA_ERROR", f"Ollama {path} returned non-JSON: {r.text[:200]!r}",
                           hint="Is the URL an Ollama server? Check OLLAMA_HOST.", retryable=True) from e
        return data if isinstance(data, dict) else {"value": data}

    # ---- metadata -----------------------------------------------------------------------------
    def version(self) -> str:
        return str(self._request("GET", "/api/version").get("version") or "")

    def is_running(self) -> bool:
        try:
            self._request("GET", "/api/version", timeout=defaults.PROBE_TIMEOUT_S)
            return True
        except FtmError:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        return list(self._request("GET", "/api/tags").get("models") or [])

    def ps(self) -> list[dict[str, Any]]:
        return list(self._request("GET", "/api/ps").get("models") or [])

    def show(self, model: str) -> dict[str, Any]:
        return self._request("POST", "/api/show", {"model": model}, model=model)

    def has_model(self, model: str) -> bool:
        key = model_key(model)
        return any(model_key(str(m.get("name") or m.get("model") or "")) == key for m in self.list_models())

    # ---- generation ---------------------------------------------------------------------------
    def chat(self, model: str, messages: list[dict[str, Any]], options: dict[str, Any] | None = None,
             keep_alive: str | int | None = None, timeout: float | None = defaults.MCP_ASK_TIMEOUT_S
             ) -> dict[str, Any]:
        """One non-streaming /api/chat call. Returns the raw response plus `content` and `tokens_per_sec`."""
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": options or {}}
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        data = self._request("POST", "/api/chat", body, timeout=timeout, model=model)
        msg = data.get("message")
        if not isinstance(msg, dict):
            raise FtmError("OLLAMA_ERROR", f"Unexpected /api/chat response: {str(data)[:200]}",
                           hint="Check that the URL is an Ollama server (OLLAMA_HOST).", retryable=True)
        return self._with_stats(data, str(msg.get("content") or ""))

    def generate_raw(self, model: str, prompt: str, options: dict[str, Any] | None = None,
                     keep_alive: str | int | None = None, timeout: float | None = defaults.MCP_ASK_TIMEOUT_S
                     ) -> dict[str, Any]:
        """/api/generate with raw=true: `prompt` is sent to the model verbatim (no TEMPLATE)."""
        body: dict[str, Any] = {"model": model, "prompt": prompt, "raw": True, "stream": False,
                                "options": options or {}}
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        data = self._request("POST", "/api/generate", body, timeout=timeout, model=model)
        return self._with_stats(data, str(data.get("response") or ""))

    @staticmethod
    def _with_stats(data: dict[str, Any], content: str) -> dict[str, Any]:
        out = {**data, "content": content, "tokens_per_sec": tokens_per_sec(data)}
        for k in ("eval_count", "eval_duration", "prompt_eval_count", "total_duration", "load_duration"):
            out.setdefault(k, 0)
        return out

    # ---- model management ---------------------------------------------------------------------
    def copy(self, source: str, destination: str) -> None:
        self._request("POST", "/api/copy", {"source": source, "destination": destination}, model=source)

    def delete(self, model: str) -> bool:
        """`ollama rm`; False when the model did not exist."""
        try:
            self._request("DELETE", "/api/delete", {"model": model}, model=model)
        except FtmError as e:
            if e.code == "MODEL_MISSING":
                return False
            raise
        return True

    def unload(self, model: str) -> bool:
        """Evict the model from memory now (keep_alive 0); False when it does not exist."""
        try:
            self._request("POST", "/api/generate", {"model": model, "keep_alive": 0}, model=model)
        except FtmError as e:
            if e.code == "MODEL_MISSING":
                return False
            raise
        return True

    def release_vram(self, prefix: str | None = defaults.OLLAMA_MODEL_PREFIX) -> list[str]:
        """Best effort: unload every loaded model whose name starts with `prefix` (None = all) so a
        training job gets the GPU (Ollama otherwise keeps eval/`ask` models resident for its keep-alive).
        Never raises; returns the names unloaded."""
        try:
            loaded = [str(m.get("name") or m.get("model") or "") for m in self.ps()]
        except FtmError:
            return []
        done = []
        for name in loaded:
            if name and (prefix is None or name.startswith(prefix)):
                try:
                    if self.unload(name):
                        done.append(name)
                except FtmError as e:
                    log(f"could not unload {name}: {e.message}")
        return done

    def create_model(self, name: str, modelfile: Path, exe: Path | None = None,
                     timeout: float = defaults.OLLAMA_CREATE_TIMEOUT_S) -> str:
        """`ollama create <name> -f <modelfile>` (run from the Modelfile's folder). Returns cleaned output."""
        exe = exe or find_ollama_exe()
        if exe is None:
            raise FtmError("NO_OLLAMA", "The `ollama` command was not found.",
                           hint="Install Ollama from https://ollama.com/download (it must be on PATH or in its "
                                "default location), then retry.")
        modelfile = Path(modelfile).resolve()
        env = dict(os.environ, OLLAMA_HOST=self.url)  # the CLI must talk to the same server we query
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            cp = subprocess.run([str(exe), "create", name, "-f", str(modelfile)], cwd=str(modelfile.parent),
                                capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                                stdin=subprocess.DEVNULL, timeout=timeout, check=False, **kwargs)
        except subprocess.TimeoutExpired as e:
            raise FtmError("OLLAMA_CREATE", f"`ollama create {name}` did not finish within {timeout:.0f}s.",
                           hint="Ollama may be stuck copying the model (slow or full disk); check `ollama list` "
                                "and free space, then retry.", retryable=True) from e
        except OSError as e:
            raise FtmError("NO_OLLAMA", f"Could not run {exe}: {e}",
                           hint="Reinstall Ollama (https://ollama.com/download), then retry.") from e
        output = clean_cli_output((cp.stdout or "") + "\n" + (cp.stderr or ""))
        if cp.returncode != 0:
            raise FtmError("OLLAMA_CREATE", f"`ollama create {name}` failed (exit {cp.returncode}):\n{output}",
                           hint=create_hint(output), retryable=True)
        return output

    # ---- benchmark ----------------------------------------------------------------------------
    def bench(self, model: str, runs: int = defaults.BENCH_RUNS, options: dict[str, Any] | None = None,
              timeout: float = defaults.BENCH_TIMEOUT_S) -> dict[str, Any]:
        """Generation speed as served: a warm-up load, `runs` timed /api/chat calls, then /api/ps.

        Uses the model's own Modelfile parameters (num_ctx etc.), so VRAM use matches serving.
        """
        opts = {"temperature": 0, "seed": defaults.SEED, "num_predict": defaults.BENCH_GEN_TOKENS,
                **(options or {})}
        messages = [{"role": "user", "content": defaults.BENCH_PROMPT}]
        warm = self.chat(model, messages, {**opts, "num_predict": 1}, timeout=timeout)
        speeds: list[float] = []
        for _ in range(max(1, runs)):
            r = self.chat(model, messages, opts, timeout=timeout)
            if r.get("tokens_per_sec"):
                speeds.append(float(r["tokens_per_sec"]))
        entry = ps_entry(self.ps(), model) or {}
        size, size_vram = int(entry.get("size") or 0), int(entry.get("size_vram") or 0)
        return {
            "tokens_per_sec": round(statistics.mean(speeds), 2) if speeds else 0.0,
            "runs": speeds,
            "load_seconds": round(float(warm.get("load_duration") or 0) / 1e9, 2),
            "size": size,
            "size_vram": size_vram,
            "fully_on_gpu": bool(size) and size_vram >= size,
            "context_length": entry.get("context_length"),
        }


# ---- llama.cpp tag that the installed Ollama vendors ----------------------------------------------
def llama_cpp_tag(version: str | None, paths: Paths | None = None, transport: httpx.BaseTransport | None = None,
                  timeout: float = defaults.LLAMA_CPP_TAG_TIMEOUT_S) -> str:
    """llama.cpp tag (e.g. 'b13085') vendored by Ollama `version`, cached in <home>/tools/llama_cpp_tag.json.

    Falls back to defaults.LLAMA_CPP_FALLBACK_TAG when the version is unknown or GitHub is unreachable
    (the fallback is not cached, so the next online run gets the real tag).
    """
    version = (version or "").strip().lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?", version):
        return defaults.LLAMA_CPP_FALLBACK_TAG
    cache_file = paths.tools / "llama_cpp_tag.json" if paths else None
    try:
        cache = (read_json(cache_file, default={}) or {}) if cache_file else {}
    except (OSError, ValueError):  # a corrupt cache must not fail the export: refetch and rewrite it
        cache = {}
    if not isinstance(cache, dict):
        cache = {}
    entry = cache.get(version)
    hit = parse_tag(str(entry.get("tag", ""))) if isinstance(entry, dict) else None
    if hit:
        return hit
    url = defaults.LLAMA_CPP_TAG_URL.format(version=version)
    try:
        with httpx.Client(transport=transport, timeout=timeout, follow_redirects=True) as c:
            r = c.get(url)
        tag = parse_tag(r.text) if r.status_code == 200 else None
    except httpx.HTTPError as e:
        log(f"llama.cpp tag lookup for Ollama {version} failed ({type(e).__name__}); "
            f"using {defaults.LLAMA_CPP_FALLBACK_TAG}")
        return defaults.LLAMA_CPP_FALLBACK_TAG
    if not tag:
        log(f"no llama.cpp tag published for Ollama {version} (HTTP {r.status_code}); "
            f"using {defaults.LLAMA_CPP_FALLBACK_TAG}")
        return defaults.LLAMA_CPP_FALLBACK_TAG
    if cache_file:
        cache[version] = {"tag": tag, "fetched": now_iso()}
        write_json(cache_file, cache)
    return tag
