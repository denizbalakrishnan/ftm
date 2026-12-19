"""Home-directory resolution and every path the engine reads or writes (ARCHITECTURE §3)."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from . import defaults
from .util import FtmError, read_json, write_json

CONFIG_FILE = Path.home() / ".ftm" / "config.json"
ENGINE_SRC = Path(__file__).resolve().parent.parent  # .../engine/src
ENGINE_DIR = ENGINE_SRC.parent  # .../engine
PLUGIN_ROOT = ENGINE_DIR.parent  # .../plugins/ftm
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,31}$")
GOLDEN_EXT_TAG_RE = re.compile(r"^ext[0-9]+$")  # golden extension sets: data/golden_<tag>.jsonl


def load_config() -> dict:
    return read_json(CONFIG_FILE, default={}) or {}


def save_config(cfg: dict) -> None:
    write_json(CONFIG_FILE, cfg)


def clean_setting(value: str | None) -> str | None:
    """Empty strings and unexpanded `${...}` placeholders (e.g. an unset plugin userConfig) mean 'unset'."""
    if value is None:
        return None
    value = value.strip()
    if not value or "${" in value:
        return None
    return value


def _expand(raw: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(raw))).resolve()


def resolve_home(cli_home: str | None = None) -> Path:
    raw = (clean_setting(cli_home) or clean_setting(os.environ.get("FTM_HOME"))
           or clean_setting(load_config().get("home")) or str(Path.home() / "ftm"))
    return _expand(raw)


def home_source(home: Path) -> str:
    """Which setting `home` comes from: "env" (FTM_HOME, i.e. the plugin's `home` option, which outranks
    `ftm config set home`), "config" (~/.ftm/config.json), "default" or "cli" (--home)."""
    home = Path(home).resolve()
    env = clean_setting(os.environ.get("FTM_HOME"))
    if env and _expand(env) == home:
        return "env"
    cfg = clean_setting(load_config().get("home"))
    if cfg and _expand(cfg) == home:
        return "config"
    return "default" if home == _expand(str(Path.home() / "ftm")) else "cli"


def move_home_hint(home: Path, example: str = "C:/ftm") -> str:
    """How to point ftm at another home, depending on where the current one comes from."""
    if home_source(home) == "env":
        return (f"The home comes from FTM_HOME (the plugin's `home` option): change that option (`/plugin`, "
                f"ftm, configure) or the variable to a short path such as {example}.")
    return f"Run `ftm config set home {example}` (or another path)."


def home_warnings(home: Path) -> list[str]:
    warnings = []
    if sys.platform == "win32" and len(str(home)) > defaults.WINDOWS_MAX_HOME_CHARS:
        warnings.append(
            f"Home path is {len(str(home))} characters; Windows' 260-character path limit breaks the "
            f"Hugging Face cache and torch install under long paths. Use a short path such as "
            f"C:\\ftm or %USERPROFILE%\\ftm (<= {defaults.WINDOWS_MAX_HOME_CHARS} chars)."
        )
    return warnings


def validate_name(name: str) -> str:
    if not NAME_RE.match(name or ""):
        raise FtmError("BAD_NAME", f"Invalid project name {name!r}",
                       hint="Use 2-32 chars: lowercase letters, digits and dashes, starting with a letter or digit.")
    return name


def validate_golden_tag(tag: str) -> str:
    if not GOLDEN_EXT_TAG_RE.match(tag or ""):
        raise FtmError("BAD_TAG", f"Invalid golden extension tag {tag!r}",
                       hint="Use ext1, ext2, ... (`ext` followed by digits).")
    return tag


def round_name(n: int) -> str:
    return f"r{int(n):03d}"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def project_json(self) -> Path:
        return self.root / "project.json"

    @property
    def spec(self) -> Path:
        return self.root / "spec.yaml"

    @property
    def data(self) -> Path:
        return self.root / "data"

    def source_dir(self, source: str) -> Path:
        if source not in ("real", "synthetic", "feedback"):
            raise FtmError("BAD_SOURCE", f"Unknown data source {source!r}", hint="Use real, synthetic or feedback.")
        return self.data / source

    @property
    def golden(self) -> Path:
        return self.data / "golden.jsonl"

    @property
    def golden_lock(self) -> Path:
        return self.data / "golden.lock.json"

    def golden_ext(self, tag: str) -> Path:
        """An exam extension (kept outside data/real|synthetic|feedback, so never training data)."""
        return self.data / f"golden_{validate_golden_tag(tag)}.jsonl"

    def golden_ext_lock(self, tag: str) -> Path:
        return self.data / f"golden_{validate_golden_tag(tag)}.lock.json"

    def golden_ext_tags(self) -> list[str]:
        """Tags of the locked extensions, in numeric order (ext2 before ext10)."""
        if not self.data.is_dir():
            return []
        tags = [p.name[len("golden_"):-len(".lock.json")] for p in self.data.glob("golden_*.lock.json")]
        return sorted((t for t in tags if GOLDEN_EXT_TAG_RE.match(t)), key=lambda t: (int(t[3:]), t))

    def golden_ext_orphan_tags(self) -> list[str]:
        """Tags of extension files (data/golden_<tag>.jsonl) whose lock is missing: a tampered exam."""
        if not self.data.is_dir():
            return []
        locked = set(self.golden_ext_tags())
        tags = [p.name[len("golden_"):-len(".jsonl")] for p in self.data.glob("golden_*.jsonl")]
        return sorted((t for t in tags if GOLDEN_EXT_TAG_RE.match(t) and t not in locked),
                      key=lambda t: (int(t[3:]), t))

    @property
    def rounds(self) -> Path:
        return self.root / "rounds"

    def round_dir(self, n: int) -> Path:
        return self.rounds / round_name(n)

    @property
    def ledger(self) -> Path:
        return self.root / "ledger.jsonl"

    @property
    def usage(self) -> Path:
        return self.root / "usage.jsonl"

    @property
    def usage_ratings(self) -> Path:
        return self.root / "usage_ratings.jsonl"

    def ollama_model(self, n: int) -> str:
        return f"{defaults.OLLAMA_MODEL_PREFIX}{self.name}:{round_name(n)}"

    @property
    def ollama_latest(self) -> str:
        return f"{defaults.OLLAMA_MODEL_PREFIX}{self.name}:latest"


@dataclass(frozen=True)
class Paths:
    home: Path

    @property
    def train_venv(self) -> Path:
        return self.home / "train-venv"

    @property
    def train_python(self) -> Path:
        if sys.platform == "win32":
            return self.train_venv / "Scripts" / "python.exe"
        return self.train_venv / "bin" / "python"

    @property
    def hf_home(self) -> Path:
        return self.home / "hf"

    @property
    def tools(self) -> Path:
        return self.home / "tools"

    def llama_cpp_dir(self, tag: str) -> Path:
        return self.tools / f"llama.cpp-{tag}"

    @property
    def registry(self) -> Path:
        return self.home / "registry.json"

    @property
    def jobs(self) -> Path:
        return self.home / "jobs"

    @property
    def projects(self) -> Path:
        return self.home / "projects"

    def project(self, name: str) -> ProjectPaths:
        return ProjectPaths(self.projects / validate_name(name))

    def list_projects(self) -> list[str]:
        if not self.projects.exists():
            return []
        return sorted(p.name for p in self.projects.iterdir() if (p / "project.json").exists())

    def worker_env(self) -> dict[str, str]:
        """Environment for train-venv workers: our package on PYTHONPATH, HF cache under home."""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ENGINE_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["HF_HOME"] = str(self.hf_home)
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["FTM_HOME"] = str(self.home)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        return env
