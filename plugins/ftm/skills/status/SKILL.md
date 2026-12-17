---
name: status
description: Shows where the user's ftm fine-tuned models stand - projects, champion metrics, acceptance-criteria table, recent rounds, running jobs and disk use - and explains how to use a model (MCP ask tool, ollama run, Claude Desktop) and how to free disk space. Use when the user asks how their model is doing, which models they have, how to use or connect the model, how much disk ftm uses, or runs /ftm:status. Not for training or improving a model (use ftm:improve) or creating a new one (use ftm:start).
argument-hint: "[project name]"
allowed-tools: Bash(UV_PROJECT_ENVIRONMENT=* uv run --frozen --quiet --project * ftm *) Read
---

# ftm: status, usage and housekeeping

Project (may be empty = all): $ARGUMENTS

## How to run the engine

In this skill, `ftm <command>` always means this exact Bash command (one line):

```bash
UV_PROJECT_ENVIRONMENT="${CLAUDE_PLUGIN_DATA}/venv" FTM_HOME="${user_config.home}" OLLAMA_HOST="${user_config.ollama_url}" uv run --frozen --quiet --project "${CLAUDE_PLUGIN_ROOT}/engine" ftm <command>
```

(PowerShell only, if there is no Bash: `$env:UV_PROJECT_ENVIRONMENT="${CLAUDE_PLUGIN_DATA}/venv"; $env:FTM_HOME="${user_config.home}"; $env:OLLAMA_HOST="${user_config.ollama_url}"; uv run --frozen --quiet --project "${CLAUDE_PLUGIN_ROOT}/engine" ftm <command>`.)

`--project <name>` goes after the subcommand. Every command prints one JSON envelope; read
`summary`, `data` and `next_actions`. Put every path argument in double quotes (Windows paths
contain backslashes, which Bash eats when unquoted).

## Step 1 - Overview

1. Run `ftm status`. Note `data.home`, `data.disk_free_gb`, `data.train_env_installed` and the
   `data.projects` list.
2. If there are no projects, say so and suggest `/ftm:start`. Stop.
3. For each project (or only the one in the arguments), run `ftm report --project <name>` and
   `ftm next --project <name>`.

Done when: you have status, report and next for each project of interest.

## Step 2 - Present it

For each project, in this order and briefly:
1. One line: name, task, state, current round, champion round, Ollama model (`ftm-<name>:latest`).
2. Champion metrics: score, check pass rate, quality, win rate, tokens/s, quant.
3. Acceptance criteria table from the champion's `metrics.by_criterion` (read
   `<home>/projects/<name>/rounds/r<champion>/metrics.json` if the status data lacks it):

   | Criterion | Value | Threshold | Met |
   |---|---|---|---|

   Use the criterion descriptions from `<home>/projects/<name>/spec.yaml`.
4. Last 5 rounds from `ftm report` (round, hypothesis, accepted, score) as a compact table.
5. What happens next (`ftm next` summary). If a job is running, show its progress
   (`ftm job status <job_id>`). If `data.last_job_error` is present, say which job failed and
   why (`kind`, `code`, `message`) and suggest `/ftm:improve` to fix and retry it; if the state
   is `paused`, give `data.pause_reason`.
6. Disk: free space and the ftm home size by area if the user asked about disk (approximate with
   the sizes in `${CLAUDE_PLUGIN_ROOT}/references/hardware.md` "Disk budget").

Done when: the user has the overview; offer `/ftm:improve` if the loop is not finished.

## Using the model

Only explain the parts the user asked about.

- **From Claude Code (this plugin)**: the `ftm` MCP server exposes `ask(prompt, project?)`,
  `list_models()`, `model_info(project)` and `rate_output(output_id, rating, comment?,
  correction?)` (tool names `mcp__plugin_ftm_ftm__ask`, ...). Ratings and corrections given through
  `rate_output` feed the next training round. Example: "ask my notes2json model to process this".
- **From a terminal**: `ollama run ftm-<name>` (the `latest` tag is always the champion), or the
  HTTP API at the configured Ollama URL (`${user_config.ollama_url}`), model `ftm-<name>:latest`.
  The system prompt and non-thinking template are baked into the Ollama model.
- **From Claude Desktop**: add this server to Claude Desktop's config file. Ask the user first
  (it changes another app's configuration), back the file up, and merge, never overwrite other
  servers.
  - Windows: `%APPDATA%\Claude\claude_desktop_config.json`, or for the Microsoft Store (MSIX)
    install `%LOCALAPPDATA%\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Roaming\Claude\claude_desktop_config.json`
    (use whichever exists; if unsure, the user can open the right file from Claude Desktop's
    Settings > Developer > Edit Config).
  - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`.
  - Entry (absolute paths, forward slashes are fine on Windows):

    ```json
    {"mcpServers": {"ftm": {
      "command": "uv",
      "args": ["run", "--frozen", "--quiet", "--project", "${CLAUDE_PLUGIN_ROOT}/engine", "ftm", "mcp"],
      "env": {"UV_PROJECT_ENVIRONMENT": "${CLAUDE_PLUGIN_DATA}/venv", "FTM_HOME": "<home>",
              "OLLAMA_HOST": "${user_config.ollama_url}"}
    }}}
    ```

    Replace `<home>` with `data.home` from `ftm status`. Claude Desktop must be restarted. The
    plugin path changes when the plugin updates; re-run `/ftm:status` and update the entry then.
    If `uv` is not found by Desktop, use the absolute path of `uv` (`where uv` / `which uv`).

## Housekeeping: free disk space

1. `ftm prune --dry-run --project <name>` shows what would be deleted (`data.removed`: adapters
   of rounds that are neither the champion nor the current round, and leftover temporary export
   files of every round except the current one) and how much space that frees
   (`data.freed_gb`). It refuses with `BUSY` while a job runs (an export uses those files): say
   so and offer it again after the job finishes.
2. Show the list and the size, ask the user (AskUserQuestion: "Delete them (Recommended)" /
   "Keep"), and only then run `ftm prune --project <name>`. Deleted adapters cannot be restored;
   champions, golden data, metrics and Ollama models of the champion are never touched.
3. Large items outside ftm's control: unused Ollama models (`ollama list`, `ollama rm <model>`,
   only ones the user names) and the Hugging Face cache under `<home>/hf` (needed for training;
   delete only if the user is done with ftm). Warn before removing the current round's model
   (`ftm-<name>:r<current round>`): evaluation and decide then fail with `MODEL_MISSING` until
   `ftm export --reexport --project <name>` rebuilds it.
