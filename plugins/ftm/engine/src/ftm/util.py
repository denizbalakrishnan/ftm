"""Small shared helpers: time, atomic JSON/JSONL I/O, the CLI envelope and errors."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


# ---- time -------------------------------------------------------------------
def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def stamp() -> str:
    """Compact UTC stamp for ids, e.g. 20261217T193000Z."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_iso(s: str) -> _dt.datetime:
    return _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def age_seconds(iso: str | None) -> float:
    if not iso:
        return float("inf")
    return (_dt.datetime.now(_dt.timezone.utc) - parse_iso(iso)).total_seconds()


# ---- errors -----------------------------------------------------------------
class FtmError(Exception):
    """An expected failure with a code, a root-cause hint and whether retrying is safe."""

    def __init__(self, code: str, message: str, hint: str = "", retryable: bool = False,
                 next_actions: list[str] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.retryable = retryable
        self.next_actions = next_actions or []


# ---- envelope ---------------------------------------------------------------
@dataclass
class Envelope:
    status: str = "ok"  # ok | error | needs_action | running
    summary: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    next_actions: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {"status": self.status, "summary": self.summary, "data": self.data,
             "next_actions": self.next_actions, "artifacts": [str(a) for a in self.artifacts]}
        if self.error:
            d["error"] = self.error
        return d

    @classmethod
    def from_error(cls, e: FtmError) -> "Envelope":
        return cls(status="error", summary=e.message, next_actions=e.next_actions,
                   error={"code": e.code, "hint": e.hint, "retryable": e.retryable})


def emit(env: Envelope) -> None:
    sys.stdout.write(json.dumps(env.to_dict(), indent=2, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def log(*parts: Any) -> None:
    print("[ftm]", *parts, file=sys.stderr, flush=True)


# ---- files ------------------------------------------------------------------
def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def iter_jsonl(path: Path) -> Iterator[tuple[int, Any]]:
    """Yield (line_number, obj). Raises FtmError on malformed JSON with the line number."""
    with open(path, encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield i, json.loads(line)
            except json.JSONDecodeError as e:
                raise FtmError("BAD_JSONL", f"{path}:{i}: invalid JSON ({e.msg})",
                               hint="Fix or remove that line and retry.") from e


def read_jsonl(path: Path) -> list[Any]:
    path = Path(path)
    if not path.exists():
        return []
    return [obj for _, obj in iter_jsonl(path)]


def write_jsonl(path: Path, rows: Iterable[Any]) -> int:
    lines = [json.dumps(r, ensure_ascii=False, default=str) for r in rows]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def append_jsonl(path: Path, row: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dir_size(path: Path) -> int:
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def gb(n_bytes: float) -> float:
    return round(n_bytes / 1024**3, 2)
