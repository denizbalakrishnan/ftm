# Contributing

Thanks for helping. ftm is small on purpose; keep changes focused.

## Layout

- `plugins/ftm/engine/` - the Python engine (`ftm` CLI, MCP server, workers). Light env deps
  only (`mcp`, `httpx`, `pyyaml`); torch and friends are imported only inside worker functions
  that run in the training venv.
- `plugins/ftm/skills/`, `agents/`, `references/` - what Claude reads.
- `docs/ARCHITECTURE.md` - the contract (formats, states, CLI envelope). Change code and the
  contract in the same pull request.

## Development

```bash
cd plugins/ftm/engine
uv sync --group dev          # the dev group (pytest, ruff) is not installed by default
uv run --group dev ruff check --select E9,F63,F7,F82,F401 src tests   # the rules CI enforces
uv run --group dev pytest -q # fast tests; GPU/Ollama tests are opt-in: -m gpu / -m ollama
```

`pyproject.toml` sets `default-groups = []` so users' light env never gets pytest or ruff; a
plain `uv sync` / `uv run pytest` therefore has no test tools. CI runs the same commands with
`--frozen`.

Try the plugin from a checkout without installing it: `claude --plugin-dir ./plugins/ftm`, and
validate manifests with `claude plugin validate .` and `claude plugin validate ./plugins/ftm`.

## Rules

- Every tunable number lives in `ftm/defaults.py`.
- Expected failures raise `FtmError(code, message, hint, retryable)` with a root-cause hint.
- Keep pure logic separate from I/O so it is unit-testable; add tests for new behaviour.
- Paths via `pathlib`, subprocesses as argument lists (no `shell=True`); Windows, Linux and
  macOS must all work.
- Skills stay under 500 lines; put detail in `references/`.

## Pull requests

Describe the problem, the change, and how you tested it (include GPU model for training changes).
By contributing you agree that your contributions are licensed under the MIT License.
