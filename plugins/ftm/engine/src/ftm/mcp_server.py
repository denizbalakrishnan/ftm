"""MCP server (`ftm mcp`, stdio): lets Claude use the user's own fine-tuned local models (ARCHITECTURE §14).

Light env only (mcp, httpx, pyyaml). The tool bodies are plain functions over `Paths` plus a chat
callable so they can be unit-tested without MCP; `build_server` only wraps them as tools and turns
`FtmError` into MCP tool errors that carry the recovery hint. Logs go to stderr; stdout is the
JSON-RPC channel.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Annotated, Any, NotRequired, Protocol

import httpx
import yaml
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BeforeValidator, Field
from typing_extensions import TypedDict  # pydantic needs typing_extensions' TypedDict < 3.12

from . import defaults
from .paths import NAME_RE, Paths, ProjectPaths, resolve_home
from .project import Project, registry_load
from .util import FtmError, append_jsonl, log, now_iso, read_json

SERVER_NAME = "ftm"
SERVER_VERSION = "0.1.0"
START_SKILL = "ftm:start"
KEY_METRICS = ("check_pass_rate", "quality", "score", "win_rate", "tokens_per_sec", "chosen_quant")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_ROUND_TAG_RE = re.compile(r":r(\d+)$")
# The MCP SDK runs sync tools in worker threads: serialise log appends so two concurrent tool calls
# never interleave a long (multi-write) JSONL line.
_LOG_LOCK = threading.Lock()

INSTRUCTIONS = (
    "These tools reach the user's own small language models, fine-tuned locally with ftm for specific "
    "tasks and served by Ollama on this machine (private, offline, no API cost). Call `list_models` to "
    "see which models exist and what task each was trained for. When the user asks for something that "
    "matches a model's task, call `ask` with that project instead of doing the task yourself, and show "
    "or use its output; `model_info` explains a model's intended use and how well it scored. When the "
    "user judges an answer (good, wrong, or corrected), offer `rate_output` with the output_id from "
    "`ask`: ratings and corrections feed the next training round. If there are no models yet, the "
    f"user can train one with the {START_SKILL} skill."
)


# ---- chat transport -----------------------------------------------------------------------------
class ChatClient(Protocol):
    """Shape shared with `ftm.ollama.OllamaClient.chat`: one non-streaming /api/chat call."""

    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any],
             timeout: float | None = None) -> dict[str, Any]: ...


class MiniOllama:
    """Private minimal Ollama client (used when `ftm.ollama` is absent, and in tests via `transport`).

    Returns the raw /api/chat JSON plus `content` and `tokens_per_sec`; HTTP failures surface as httpx
    exceptions and are turned into hinted FtmErrors by `chat_once`.
    """

    def __init__(self, base_url: str = defaults.OLLAMA_URL, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url
        self.transport = transport

    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any],
             timeout: float | None = None) -> dict[str, Any]:
        body = {"model": model, "messages": messages, "stream": False, "options": options}
        with httpx.Client(base_url=self.base_url, transport=self.transport, trust_env=False,
                          timeout=timeout or defaults.MCP_ASK_TIMEOUT_S) as client:
            resp = client.post("/api/chat", json=body)
            resp.raise_for_status()
            data = resp.json()
        if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
            raise FtmError("OLLAMA_ERROR", f"Unexpected Ollama response: {str(data)[:200]}",
                           hint="Check that the URL is an Ollama server with the /api/chat endpoint.")
        return {**data, "content": data["message"].get("content") or "", "tokens_per_sec": tokens_per_sec(data)}


def default_client(ollama_url: str = defaults.OLLAMA_URL,
                   transport: httpx.BaseTransport | None = None) -> ChatClient:
    """The shared `ftm.ollama.OllamaClient` when installed (so eval and serving match), else MiniOllama."""
    if transport is None and ollama_url == defaults.OLLAMA_URL:
        try:
            from .ollama import OllamaClient  # type: ignore[attr-defined]
            return OllamaClient()
        except ImportError:
            pass
    return MiniOllama(ollama_url, transport)


def chat_once(client: ChatClient, model: str, messages: list[dict[str, str]], options: dict[str, Any],
              timeout_s: float = defaults.MCP_ASK_TIMEOUT_S) -> tuple[str, float | None]:
    """(answer text with think blocks removed, tokens/s); every transport failure -> hinted FtmError."""
    try:
        resp = client.chat(model=model, messages=messages, options=options, timeout=timeout_s)
    except FtmError:
        raise
    except httpx.ConnectError as e:
        raise FtmError("OLLAMA_DOWN", f"Ollama is not reachable ({e}).",
                       hint="Start Ollama (`ollama serve`, or open the Ollama app); if it listens elsewhere, "
                            "set the plugin's Ollama URL (OLLAMA_HOST). Then retry.", retryable=True) from e
    except httpx.TimeoutException as e:
        raise FtmError("OLLAMA_TIMEOUT", f"{model} did not answer within {timeout_s:.0f}s.",
                       hint="The first call loads the model into memory; retry, or pass a smaller max_tokens.",
                       retryable=True) from e
    except httpx.HTTPStatusError as e:
        status, detail = e.response.status_code, _error_text(e.response)
        if status == 404:
            raise FtmError("MODEL_MISSING", f"Ollama has no model {model} ({detail}).",
                           hint="The registry points at a model Ollama no longer has (`ollama list` shows "
                                "what is installed). If the champion is the project's current round, rebuild it "
                                "with `ftm export --reexport`; otherwise the next accepted round of /ftm:improve "
                                "recreates `ftm-<project>:latest`.") from e
        raise FtmError("OLLAMA_ERROR", f"Ollama returned HTTP {status}: {detail}",
                       hint="Usually memory pressure or a bad request; close other GPU apps or lower "
                            "max_tokens, then retry.", retryable=status >= 500) from e
    except (httpx.HTTPError, ValueError) as e:
        raise FtmError("OLLAMA_ERROR", f"Ollama request failed: {e}",
                       hint="Check that Ollama is healthy (`ollama ps`), then retry.", retryable=True) from e
    content = resp.get("content")
    if not isinstance(content, str):
        message = resp.get("message")
        content = message.get("content", "") if isinstance(message, dict) else ""
    tps = resp.get("tokens_per_sec")
    tps = round(float(tps), 1) if isinstance(tps, (int, float)) and tps else tokens_per_sec(resp)
    return strip_think(content), tps


def _error_text(resp: httpx.Response) -> str:
    try:
        resp.read()
        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
    except (ValueError, httpx.HTTPError):
        pass
    return resp.text[:200]


# ---- pure helpers -------------------------------------------------------------------------------
def strip_think(text: str | None) -> str:
    """Remove think blocks, a dangling `</think>` (opening tag eaten by the template) or an unclosed
    `<think>` (truncated reasoning) from a model answer. Same rule as `ftm.evaluate.strip_think`."""
    text = _THINK_RE.sub("", text or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


def tokens_per_sec(resp: dict[str, Any]) -> float | None:
    count, dur_ns = resp.get("eval_count"), resp.get("eval_duration")
    if not count or not dur_ns:
        return None
    return round(float(count) / (float(dur_ns) / 1e9), 1)


def build_options(generation: dict[str, Any] | None, max_tokens: int | None) -> dict[str, Any]:
    """Ollama options from spec.generation (non-thinking sampling), num_predict bounded by MCP_MAX_TOKENS."""
    gen = {**defaults.DEFAULT_GENERATION, **defaults.NON_THINKING_SAMPLING,
           **{k: v for k, v in (generation or {}).items() if v is not None}}
    num_predict = int(max_tokens or gen["max_tokens"])
    return {
        "temperature": float(gen["temperature"]),
        "top_p": gen["top_p"],
        "top_k": gen["top_k"],
        "num_predict": max(1, min(num_predict, defaults.MCP_MAX_TOKENS)),
        "num_ctx": int(gen["num_ctx"]),
    }


def build_messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system}] if system else []
    return messages + [{"role": "user", "content": prompt}]


def _check_text(name: str, value: str | None, limit: int, required: bool = False) -> None:
    if value is None or value == "":
        if required:
            raise FtmError("BAD_INPUT", f"{name} is empty.", hint=f"Pass a non-empty {name}.")
        return
    if len(value) > limit:
        raise FtmError("BAD_INPUT", f"{name} is {len(value)} characters; the limit is {limit}.",
                       hint=f"Shorten {name} or split the work into several calls.")


def _round_of(entry: dict[str, Any], project: Project | None) -> int | None:
    if project is not None and project.champion_round is not None:
        return int(project.champion_round)
    m = _ROUND_TAG_RE.search(str(entry.get("champion") or ""))
    if m:
        return int(m.group(1))
    return int(entry["round"]) if isinstance(entry.get("round"), int) else None


def _load_project(pp: ProjectPaths) -> Project | None:
    try:
        return Project.load(pp)
    except (FtmError, OSError, ValueError, TypeError):
        return None


def load_spec_dict(pp: ProjectPaths) -> dict[str, Any]:
    """spec.yaml as a plain dict (validated at `ftm init`; read tolerantly here). {} when absent."""
    if not pp.spec.exists():
        return {}
    try:
        data = yaml.safe_load(pp.spec.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise FtmError("BAD_SPEC", f"Cannot read {pp.spec}: {e}",
                       hint="Fix spec.yaml (it must be valid YAML), or re-create the project.") from e
    return data if isinstance(data, dict) else {}


def _champions(paths: Paths) -> dict[str, dict[str, Any]]:
    """Registry entries that have a champion model, by project name."""
    projects = registry_load(paths).get("projects") or {}
    return {name: e for name, e in projects.items() if isinstance(e, dict) and e.get("champion")}


def resolve_model(paths: Paths, project: str | None) -> tuple[str, str, dict[str, Any]]:
    """(project, ollama model tag, registry entry); default = most recently updated champion."""
    champs = _champions(paths)
    if project:
        pp = paths.project(project)  # validates the name
        if project in champs:
            entry = champs[project]
            return project, str(entry.get("latest") or pp.ollama_latest), entry
        if pp.project_json.exists():
            raise FtmError("NO_MODEL", f"Project '{project}' has no trained model yet.",
                           hint=f"Finish its first round with the {START_SKILL} skill "
                                f"(`ftm next --project {project}` shows the next step).")
        known = ", ".join(sorted(champs)) or "none"
        raise FtmError("NO_PROJECT", f"No ftm project named '{project}'. Models available: {known}.",
                       hint="Call list_models to see the available projects.")
    if not champs:
        raise FtmError("NO_MODELS", "There are no fine-tuned models yet.",
                       hint=f"Train one with the {START_SKILL} skill.")
    name = max(champs, key=lambda n: str(champs[n].get("updated") or ""))
    entry = champs[name]
    return name, str(entry.get("latest") or paths.project(name).ollama_latest), entry


# ---- tool logic (pure over Paths + chat) --------------------------------------------------------
class AskResult(TypedDict):
    output: str
    output_id: str
    model: str
    tokens_per_sec: float | None
    project: str
    warning: NotRequired[str]


def ask(paths: Paths, client: ChatClient, prompt: str, project: str | None = None, system: str | None = None,
        max_tokens: int | None = None) -> AskResult:
    _check_text("prompt", prompt, defaults.MCP_MAX_PROMPT_CHARS, required=True)
    _check_text("system", system, defaults.MCP_MAX_PROMPT_CHARS)
    if max_tokens is not None and not 1 <= int(max_tokens) <= defaults.MCP_MAX_TOKENS:
        raise FtmError("BAD_INPUT", f"max_tokens must be 1..{defaults.MCP_MAX_TOKENS}, got {max_tokens}.",
                       hint="Omit max_tokens to use the project's default.")
    name, model, _ = resolve_model(paths, project)
    pp = paths.project(name)
    spec = load_spec_dict(pp)
    # Empty/None -> the trained system prompt (the Modelfile's SYSTEM would apply anyway).
    effective_system = system or spec.get("system_prompt") or None
    options = build_options(spec.get("generation"), max_tokens)
    output, tps = chat_once(client, model, build_messages(prompt, effective_system), options)
    output_id = "u-" + uuid.uuid4().hex[:12]
    result: AskResult = {"output": output, "output_id": output_id, "model": model,
                         "tokens_per_sec": tps, "project": name}
    warnings = []
    overflow = context_warning(prompt, effective_system, options)
    if overflow:
        warnings.append(overflow)
    row = {"id": output_id, "ts": now_iso(), "project": name, "model": model, "prompt": prompt,
           "system": effective_system, "output": output, "tokens_per_sec": tps}
    try:
        with _LOG_LOCK:
            append_jsonl(pp.usage, row)
    except OSError as e:  # the answer is still worth returning; only rating it becomes impossible
        log(f"could not append to {pp.usage}: {e}")
        warnings.append(f"Usage log not written ({e}); rate_output will not find this output_id.")
    if warnings:
        result["warning"] = " ".join(warnings)
    return result


def context_warning(prompt: str, system: str | None, options: dict[str, Any]) -> str | None:
    """Ollama silently truncates a prompt that does not fit num_ctx (minus the answer budget):
    warn when the rough token estimate says it may not fit."""
    est = int((len(prompt) + len(system or "")) / defaults.APPROX_CHARS_PER_TOKEN)
    ctx, budget = int(options["num_ctx"]), int(options["num_predict"])
    if est + budget <= ctx:
        return None
    return (f"The prompt is about {est} tokens; with max_tokens {budget} it may exceed the model's "
            f"{ctx}-token context, and Ollama truncates the start of the input silently. Split the "
            "input or lower max_tokens if the answer looks incomplete.")


class ModelEntry(TypedDict):
    project: str
    model: str
    champion: str
    round: int | None
    task: str
    metrics: dict[str, Any]
    updated: str | None


class InProgressEntry(TypedDict):
    project: str
    state: str
    round: int


class ListModelsResult(TypedDict):
    models: list[ModelEntry]
    in_progress: list[InProgressEntry]
    default_project: str | None
    note: str


def list_models(paths: Paths) -> ListModelsResult:
    champs = _champions(paths)
    models: list[ModelEntry] = []
    for name in sorted(champs, key=lambda n: str(champs[n].get("updated") or ""), reverse=True):
        e = champs[name]
        pp = paths.project(name)
        metrics = e.get("metrics") if isinstance(e.get("metrics"), dict) else {}
        models.append({
            "project": name, "model": str(e.get("latest") or pp.ollama_latest), "champion": str(e["champion"]),
            "round": _round_of(e, None),
            "task": str(e.get("task") or load_spec_dict(pp).get("task") or ""),
            "metrics": {k: metrics[k] for k in KEY_METRICS if k in metrics},
            "updated": e.get("updated"),
        })
    in_progress: list[InProgressEntry] = []
    for name in paths.list_projects():
        if name in champs:
            continue
        proj = _load_project(paths.project(name))
        if proj is not None:
            in_progress.append({"project": name, "state": proj.state, "round": proj.round})
    if models:
        note = (f"Call ask(prompt, project=...) for tasks matching a model's task; without project, "
                f"'{models[0]['project']}' is used.")
    elif in_progress:
        note = f"No model has finished training yet; continue with the {START_SKILL} skill."
    else:
        note = f"No fine-tuned models yet. Train one with the {START_SKILL} skill."
    return {"models": models, "in_progress": in_progress,
            "default_project": models[0]["project"] if models else None, "note": note}


class Criterion(TypedDict):
    id: str
    description: str
    metric: str | None
    threshold: float | None
    value: float | None
    met: bool | None


class UsageStats(TypedDict):
    asks: int
    ratings: int
    mean_rating: float | None


class ModelInfoResult(TypedDict):
    project: str
    model: str | None
    champion: str | None
    round: int | None
    state: str | None
    task: str
    input_description: str
    output_description: str
    output_format: str
    system_prompt: str
    preferences: str
    generation: dict[str, Any]
    metrics: dict[str, Any]
    acceptance_criteria: list[Criterion]
    usage: UsageStats
    intended_use: str


def _read_log(path: Path) -> list[dict[str, Any]]:
    """Tolerant JSONL read: skips blank and corrupt lines (a bad log line must not block a tool)."""
    rows: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except FileNotFoundError:
        pass
    return rows


def model_info(paths: Paths, project: str) -> ModelInfoResult:
    pp = paths.project(project)
    entry = _champions(paths).get(project)
    proj = _load_project(pp)
    if entry is None and proj is None:
        known = ", ".join(sorted(_champions(paths))) or "none"
        raise FtmError("NO_PROJECT", f"No ftm project named '{project}'. Models available: {known}.",
                       hint="Call list_models to see the available projects.")
    spec = load_spec_dict(pp)
    rnd = _round_of(entry or {}, proj)
    metrics: dict[str, Any] = {}
    if rnd is not None:
        metrics = read_json(pp.round_dir(rnd) / "metrics.json", default=None) or {}
    if not metrics and entry and isinstance(entry.get("metrics"), dict):
        metrics = dict(entry["metrics"])
    by_crit = metrics.get("by_criterion") if isinstance(metrics.get("by_criterion"), dict) else {}
    criteria: list[Criterion] = []
    for ac in spec.get("acceptance_criteria") or []:
        if not isinstance(ac, dict):
            continue
        status = by_crit.get(str(ac.get("id")), {}) if isinstance(by_crit, dict) else {}
        criteria.append({
            "id": str(ac.get("id", "")), "description": str(ac.get("description", "")),
            "metric": ac.get("metric"), "threshold": status.get("threshold", ac.get("threshold")),
            "value": status.get("value"), "met": status.get("met"),
        })
    asks = _read_log(pp.usage)
    ratings = [r["rating"] for r in _read_log(pp.usage_ratings) if isinstance(r.get("rating"), int)]
    task = str(spec.get("task") or (entry or {}).get("task") or "")
    model = str(entry.get("latest") or pp.ollama_latest) if entry else None
    if model:
        intended = (f"Use ask(prompt, project='{project}') for: {task} "
                    f"Input: {spec.get('input_description') or 'see task'}. "
                    f"Output: {spec.get('output_description') or 'see task'}.")
        unmet = [c["id"] for c in criteria if c["met"] is False]
        if unmet:
            intended += f" Not yet meeting {', '.join(unmet)}: double-check its answers."
    else:
        intended = (f"Not usable yet (state: {proj.state if proj else 'unknown'}); "
                    f"finish training with the {START_SKILL} skill.")
    return {
        "project": project, "model": model, "champion": str(entry["champion"]) if entry else None,
        "round": rnd, "state": proj.state if proj else None, "task": task,
        "input_description": str(spec.get("input_description") or ""),
        "output_description": str(spec.get("output_description") or ""),
        "output_format": str(spec.get("output_format") or "text"),
        "system_prompt": str(spec.get("system_prompt") or ""),
        "preferences": str(spec.get("preferences") or ""),
        "generation": {**defaults.DEFAULT_GENERATION, **(spec.get("generation") or {})},
        "metrics": metrics, "acceptance_criteria": criteria,
        "usage": {"asks": len(asks), "ratings": len(ratings),
                  "mean_rating": round(sum(ratings) / len(ratings), 2) if ratings else None},
        "intended_use": intended,
    }


def find_usage(paths: Paths, output_id: str) -> tuple[str, dict[str, Any]]:
    """(project, usage row) for an `ask` output id, searching every project's usage.jsonl."""
    names = set(paths.list_projects()) | set(_champions(paths))
    for name in sorted(names):
        for row in _read_log(paths.project(name).usage):
            if row.get("id") == output_id:
                return name, row
    raise FtmError("UNKNOWN_OUTPUT", f"No ask output with id '{output_id}'.",
                   hint="Use the output_id returned by ask (it looks like u-1a2b3c4d5e6f); "
                        "outputs are only rateable if their usage log was written.")


class RateResult(TypedDict):
    recorded: bool
    output_id: str
    project: str
    model: str
    rating: int
    how_it_is_used: str


def rate_output(paths: Paths, output_id: str, rating: int, comment: str | None = None,
                correction: str | None = None) -> RateResult:
    if isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 5:
        raise FtmError("BAD_INPUT", f"rating must be an integer 1-5, got {rating!r}.",
                       hint="1 = useless, 3 = usable with edits, 5 = perfect.")
    _check_text("comment", comment, defaults.MCP_MAX_COMMENT_CHARS)
    _check_text("correction", correction, defaults.MCP_MAX_PROMPT_CHARS)
    comment = (comment or "").strip() or None
    correction = (correction or "").strip() or None
    name, row = find_usage(paths, output_id)
    try:
        with _LOG_LOCK:
            append_jsonl(paths.project(name).usage_ratings, {"output_id": output_id, "ts": now_iso(),
                                                             "rating": rating, "comment": comment,
                                                             "correction": correction})
    except OSError as e:
        raise FtmError("LOG_WRITE", f"Could not record the rating in {paths.project(name).usage_ratings}: {e}",
                       hint="The ftm home is not writable (disk full, permissions, or the file is locked by "
                            "another program); fix that and retry.", retryable=True) from e
    how = (f"Logged for project '{name}'. It is summarised in the next round's feedback "
           f"(MCP usage ratings), which steers what the next training round targets.")
    if correction:
        how += (" The correction becomes a training example (source=feedback) at the next "
                "`ftm data build`; it is never added to the frozen eval set.")
    elif rating <= 2:
        how += " Tip: a corrected answer (correction=...) is the most useful feedback for retraining."
    return {"recorded": True, "output_id": output_id, "project": name, "model": str(row.get("model") or ""),
            "rating": rating, "how_it_is_used": how}


# ---- MCP wiring ---------------------------------------------------------------------------------
def format_error(e: FtmError) -> str:
    text = f"{e.code}: {e.message}"
    if e.hint:
        text += f" Hint: {e.hint}"
    if e.retryable:
        text += " (safe to retry)"
    return text


ProjectArg = Annotated[str, Field(pattern=NAME_RE.pattern, description="ftm project name (see list_models).")]


def _none_to_empty(value: Any) -> Any:
    return "" if value is None else value


# Optional free-text arguments are annotated as plain `str` ("" = omitted; an explicit null is accepted):
# the MCP SDK `json.loads` every string argument whose annotation is not exactly `str` (pre_parse_json),
# so `str | None` turned a JSON correction like '{"items": []}' into a dict and failed validation.
SystemArg = Annotated[str, BeforeValidator(_none_to_empty),
                      Field(max_length=defaults.MCP_MAX_PROMPT_CHARS,
                            description="Replace the trained system prompt (rarely needed; omit to use the "
                                        "trained one).")]
CommentArg = Annotated[str, BeforeValidator(_none_to_empty),
                       Field(max_length=defaults.MCP_MAX_COMMENT_CHARS,
                             description="What was good or wrong, in the user's words.")]
CorrectionArg = Annotated[str, BeforeValidator(_none_to_empty),
                          Field(max_length=defaults.MCP_MAX_PROMPT_CHARS,
                                description="The answer the model should have given (exactly, e.g. the "
                                            "corrected JSON).")]


def build_server(paths: Paths, http_transport: httpx.BaseTransport | None = None,
                 ollama_url: str = defaults.OLLAMA_URL) -> MCPServer:
    """The ftm MCP server over `paths`. `http_transport` replaces the network (tests use MockTransport)."""
    client = default_client(ollama_url, http_transport)
    server = MCPServer(SERVER_NAME, title="ftm: your fine-tuned local models", instructions=INSTRUCTIONS,
                       version=SERVER_VERSION, log_level="WARNING")

    def guarded(fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(paths, *args, **kwargs)
        except FtmError as e:
            log(f"tool error {format_error(e)}")
            raise ToolError(format_error(e)) from e

    @server.tool(
        name="ask", title="Ask a fine-tuned local model",
        description=("Run a prompt through one of the user's fine-tuned local models (Ollama) and return its "
                     "answer. Use it for requests matching a model's task (see list_models). The project's "
                     "trained system prompt and generation settings are applied unless overridden. Returns "
                     "output_id for rate_output."),
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False,
                                    openWorldHint=False),
    )
    def ask_tool(
        prompt: Annotated[str, Field(min_length=1, max_length=defaults.MCP_MAX_PROMPT_CHARS,
                                     description="The input for the model, phrased like its training inputs.")],
        project: Annotated[ProjectArg | None, Field(description="Project to use; default: the most recently "
                                                                "updated trained model.")] = None,
        system: SystemArg = "",
        max_tokens: Annotated[int | None, Field(ge=1, le=defaults.MCP_MAX_TOKENS,
                                                description="Cap on generated tokens; default from the "
                                                            "project's spec.")] = None,
    ) -> AskResult:
        return guarded(ask, client, prompt, project=project, system=system, max_tokens=max_tokens)

    @server.tool(
        name="list_models", title="List fine-tuned local models",
        description=("List the user's fine-tuned local models: project, Ollama model, task it was trained "
                     "for, round and key metrics, plus projects still in training."),
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                                    openWorldHint=False),
    )
    def list_models_tool() -> ListModelsResult:
        return guarded(list_models)

    @server.tool(
        name="model_info", title="Fine-tuned model details",
        description=("Details for one project: task, input/output description, champion metrics, acceptance "
                     "criteria status, usage and rating counts, and intended use."),
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                                    openWorldHint=False),
    )
    def model_info_tool(project: ProjectArg) -> ModelInfoResult:
        return guarded(model_info, project)

    @server.tool(
        name="rate_output", title="Rate a fine-tuned model answer",
        description=("Record the user's judgement of an ask output (1 = useless, 3 = usable with edits, "
                     "5 = perfect), with an optional comment and corrected answer. Ratings steer the next "
                     "training round; corrections become training examples. Only call it with the user's "
                     "own judgement."),
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False,
                                    openWorldHint=False),
    )
    def rate_output_tool(
        output_id: Annotated[str, Field(min_length=1, max_length=64, description="output_id returned by ask.")],
        rating: Annotated[int, Field(ge=1, le=5, description="1 = useless ... 5 = perfect.")],
        comment: CommentArg = "",
        correction: CorrectionArg = "",
    ) -> RateResult:
        return guarded(rate_output, output_id, rating, comment=comment, correction=correction)

    return server


def main(home: str | None = None) -> None:
    """Entry point for `ftm mcp`: serve the tools over stdio until the client disconnects."""
    paths = Paths(resolve_home(home))
    server = build_server(paths)
    log(f"mcp server starting (home={paths.home})")
    server.run(transport="stdio")
