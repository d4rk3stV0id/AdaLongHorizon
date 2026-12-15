# AdaLongHorizon

AdaLongHorizon is a research prototype for a budget-aware software engineering
agent. It inspects a local Git repository, creates a structured plan, executes
validated file operations, and independently verifies the result with the
repository's test command.

The project makes progress and completion distinct. An executor can report an
operation succeeded, but a requirement becomes durable only after the
independent verifier confirms the relevant evidence and tests pass.

## What it demonstrates

- Structured planning with versioned `Plan` and `PlanStep` models.
- Repository inspection, constrained file operations, and command execution.
- Independent verification of changed artifacts and test results.
- Persistent requirement state across bounded runtime rounds.
- Dynamic replanning for a selected requirement, with bounded retries
  and replans.
- Atomic checkpoints, action journaling, process ownership, and recovery of
  safely reconcilable interrupted work.
- Failure-isolated, normalized JSONL telemetry and execution manifests
  with explicit measurement provenance and recovery continuity.
- A deterministic provider for repeatable demos, plus optional local Ollama
  and Google Gemini providers for model-backed planning and execution with
  role-specialized Planner/Executor model, thinking, and sampling controls.
- Configurable context compaction modes (`baseline`, `compact`, `adaptive` with
  tier-0 matching `compact` identically) and Round 2+ bounded workspace diff
  continuity.
- Dynamic schema-pinned structured actions (`edit_file`, `write_file`,
  `read_file`, `search_code`, `finish`) with read-only repository inspection
  and plan-time mutation target validation.
- Local Python AST syntax gating and explicit host test classification
  (`PASSED`, `TEST_FAILED`, `ENV_UNAVAILABLE`), keeping internal verification
  `False` whenever host tests are unavailable.
- Reproducible multi-task SWE-bench Verified trial batches and paired
  statistical analysis (`agent.benchmarks.trials` and `agent.benchmarks.analysis`).

## Requirements

- Python 3.11 or later
- Git, for repository inspection and the disposable demos
- `pytest`, installed by the development extra

Optional Ollama demos require a running [Ollama](https://ollama.com/) service
and an installed model. Optional Gemini and SWE-bench features install via the
`[gemini]` and `[benchmark]` extras.

## Install

```powershell
py -m pip install -e ".[dev]"
```

The package exposes two console entry points: `ada-agent` (`agent.__main__`,
for demos and smoke tests) and `ada-cli` (`agent.cli`, for the configurable
Typer + Rich CLI). Install them into an existing environment without network
package resolution via `pip install --no-deps --no-build-isolation -e .`, or
run directly from a checkout with `py -m agent` / `py -m agent.cli`.

## Quick start

Run the deterministic end-to-end example:

```powershell
py -m agent demo
```

It creates a temporary Git repository, plans a small implementation task,
writes the proposed files through the executor, runs pytest, and prints a JSON
summary. The current checkout is not changed.

Choose the alternate deterministic task:

```powershell
py -m agent demo --task normalize
```

## Interactive CLI (`agent.cli`)

The `agent.cli` package provides a configurable `typer` + `rich` CLI alongside
the existing `agent.__main__` (`ada-agent`) entry point. Invoke it directly via
`.\.venv\Scripts\python.exe -m agent.cli` (or `ada-cli` after
`pip install --no-deps --no-build-isolation -e .`).

### Configuration (`config show`, `config wizard`, `config validate`)

Configuration resolves with explicit precedence:
**CLI flags > environment variables > `ada.toml` > `AgentConfig` defaults**.
`config show` and `config validate` check provider readiness offline and report
`GEMINI_API_KEY` status as `set`/`unset` without ever printing the key value.

```powershell
# Interactive wizard generating a UTF-8 (no BOM) ada.toml file
.\.venv\Scripts\python.exe -m agent.cli config wizard --workspace . --output ada.toml

# Inspect effective settings, per-field source provenance, and redacted env readiness
.\.venv\Scripts\python.exe -m agent.cli config show --workspace .

# Validate ada.toml schema, workspace path, and provider key readiness offline
.\.venv\Scripts\python.exe -m agent.cli config validate --workspace .
```

Example `ada.toml` produced by `config wizard` (`compact-ll` preset):

```toml
# AdaLongHorizon configuration (preset=compact-ll)

# Provider & Model
provider = "gemini"
llm_model = "gemini-3.5-flash-lite"
gemini_thinking_level = "medium"

# Context & Role Routing
context_mode = "compact"
planner_thinking = "low"
executor_thinking = "low"

# Budgets & Timeouts
max_token_estimate = 60000
max_rounds = 6
max_replans = 2
```

### Running Tasks (`run`)

Available presets: `compact-ll` (recommended Gemini default), `adaptive-ll`,
`compact-lh`, `local-ollama`, and `deterministic` (offline, zero LLM calls).
The live dashboard streams round/stage progress, `adaptive_tier`, token budget
usage, AVEs, and an honest verification badge (`internal_verified=False`
whenever `host_test_status` is `ENV_UNAVAILABLE` or `TEST_FAILED`).

```powershell
# Preview resolved configuration without executing
.\.venv\Scripts\python.exe -m agent.cli run "Fix parser edge case" --preset compact-ll --dry-run

# Run offline with the deterministic preset
.\.venv\Scripts\python.exe -m agent.cli run "Add multiply function" --workspace . --preset deterministic
```

### Run Inspection & Benchmark Wrappers (`status`, `inspect`, `benchmark`)

```powershell
# List recent executions and inspect the latest run's overview, stage tokens, and timeline
.\.venv\Scripts\python.exe -m agent.cli status --workspace . --limit 20
.\.venv\Scripts\python.exe -m agent.cli inspect --latest --workspace .

# Read-only benchmark inventory and thin wrappers around trials/analysis
.\.venv\Scripts\python.exe -m agent.cli benchmark list
.\.venv\Scripts\python.exe -m agent.cli benchmark run --spec <spec.json> [--output <dir>] [--allow-dirty]
.\.venv\Scripts\python.exe -m agent.cli benchmark summarize --experiment <exp-dir> [--evaluation <eval-dir>] --output <out-dir>
.\.venv\Scripts\python.exe -m agent.cli benchmark compare --baseline <base-dir> --optimized <opt-dir> --output <out-dir>
```

## Architecture

```text
Issue specification
        |
Repository inspection --> Planner --> versioned active plan
                                      |
                                      v
                               Executor + action journal
                                      |
                                      v
                         Intermediate postcondition assessment
                                      |
                     +----------------+----------------+
                     |                                 |
                     v                                 v
              bounded retry/replan              final verification
                                                        |
                                                        v
                                      durable verified requirement progress
```

| Component | Responsibility |
| --- | --- |
| `RepositoryAdapter` | Inspects a workspace, reads/edits/writes approved files, runs read-only inspection (`read_file_range`, `search_code`), and discovers a pytest command. |
| `Planner` | Produces structured plans and revised remaining plans. |
| `Executor` | Validates and applies one planned operation at a time. |
| `Verifier` | Assesses intermediate postconditions, runs local Python AST syntax checks, classifies host test status (`PASSED`, `TEST_FAILED`, `ENV_UNAVAILABLE`), and performs final independent verification. |
| `MEAManager` | Selects the current requirement and bounds persistent rounds. |
| `ReplanningController` | Classifies execution outcomes and permits bounded retry or replanning within one round. |
| `StateStore` and recovery module | Persist verified progress, checkpoints, action journals, and task ownership locks. |
| `TelemetryCollector` | Appends failure-isolated, versioned JSONL lifecycle events and execution manifests. |

### Completion and recovery guarantees

- Executor success and intermediate assessment are not durable requirement
  completion evidence.
- Only normal final verification can update durable verified requirement state.
- Plan revisions apply only to the requirement selected for the current runtime
  round.
  Plans are not restored across later rounds.
- Before retrying an ambiguous action such as a timeout, the agent examines the
  intended postcondition. An achieved postcondition is never blindly repeated.
- The recovery system writes atomic, versioned checkpoints and records intent before a side
  effect and outcome afterward.
- Recovery validates the full journal, reconciles only records after the
  checkpoint position, and blocks when an in-flight action cannot be safely
  reconciled.
- Ownership is task-scoped and process-level. On Windows it uses `msvcrt`
  byte-range locking; nested acquisition is permitted only on the owning thread.

## Telemetry and Instrumentation

AdaLongHorizon collects failure-isolated, normalized observational telemetry
alongside the runtime without altering planning, execution, verification,
replanning, or recovery decisions.

### Persistence layout and event model

Telemetry is stored independently from task state under:

- `.ada_artifacts/runtime/state/telemetry/executions/<execution_id>/events.jsonl`
- `.ada_artifacts/runtime/state/telemetry/executions/<execution_id>/manifest.json`
- `.ada_artifacts/runtime/state/telemetry/executions/<execution_id>/summary.json`

Each `RunEvent` record is versioned (`schema_version: 1`) and carries:

- `task_id`, `execution_id`, `segment_id`, `event_id`
- `sequence_number` (contiguous `1..N` across segments of an execution)
- `timestamp_utc` (UTC wall-clock timestamp) and `elapsed_ms` (monotonic
  `perf_counter()` duration)
- `round_number` (when applicable) and `payload`

Lifecycle events include `execution_started`, `round_started`,
`planning_completed`, `llm_invocation_completed`, `action_validation_failed`,
`tool_action_started`, `tool_action_completed`, `checkpoint_created`,
`replanning_completed`, `verification_completed`, `budget_exhausted`,
`recovery_started`, `recovery_completed`, `round_completed`, and
`execution_completed`.

### Recovery continuity and provenance

- **Execution and segment identity:** `execution_id` identifies the logical
  execution and is persisted in `RecoveryCheckpoint.telemetry_execution_id`.
  Each process/collector instantiation creates a fresh `segment_id`, and
  `TelemetryCollector` resumes `sequence_number` from the last valid persisted
  record in `events.jsonl`.
- **Stage/role attribution and compaction metadata:** `llm_invocation_completed`
  events normalize `role` (`planner`, `executor`), `stage` (`planning`,
  `replanning`, `execution`), and compaction metadata (`context_mode`,
  `adaptive_tier`, `adaptive_reason`); `summary.json` records
  `adaptive_tiers_used` and `adaptive_max_tier` for `adaptive` runs.
- **Measurement provenance:** Token and timing payloads distinguish
  `provider_reported`, `locally_measured`, `estimated`, and `unavailable`
  values so estimated counts are never conflated with provider-reported usage.
- **Failure isolation:** JSONL appends call `flush()` and `os.fsync()`. On
  resume, an incomplete trailing record is ignored without rewriting history,
  while a malformed non-final record marks the collector incomplete. Any I/O or
  manifest write failure is captured on the collector (`incomplete=True`,
  `telemetry_errors`) and never propagates into agent control decisions.

### Execution summaries and retrieval

Each execution directory may also contain a derived, versioned `summary.json`
(`schema_version: 1`) built from `events.jsonl` and `manifest.json`. The JSONL
event stream remains the underlying source of history; `summary.json` is an
idempotent, atomically replaced summary for inspection and comparison.

- **Generation:** Summaries are written automatically at run completion,
  persistent multi-round completion, recovery, and resume boundaries, and can be
  regenerated on demand via `write_execution_summary(state_root, execution_id)`
  or `get_execution_summary(..., regenerate=True)`.
- **Included metrics:** Execution identity (`task_id`, `execution_id`,
  timestamps, `active_execution_duration_ms`, `elapsed_wall_clock_ms`,
  `inter_segment_downtime_ms`, status, telemetry completeness),
  verification-grounded outcome classification (`verified_completion`,
  `partial_completion`, `blocked`, `budget_exhausted`, `failed`, `interrupted`,
  `unknown`), activity counts (rounds, planning, replanning, tool actions,
  verifications, recoveries, checkpoints), resource usage (`llm_calls`, separate
  `provider_reported_*` and `estimated_tokens`, `provider_call_duration_ms`,
  `tool_actions`), and ordered `segments`.
- **Duration semantics:** `active_execution_duration_ms` sums each segment's
  monotonic `perf_counter()` duration, whereas `elapsed_wall_clock_ms` measures
  wall-clock time from first event to completion and `inter_segment_downtime_ms`
  tracks gaps between recovery segments so recovery downtime is never presented
  as active execution time.
- **Recovery aggregation:** Multiple process segments sharing an `execution_id`
  are aggregated into one logical summary while preserving per-segment sequence
  ranges and deduplicating repeated event IDs or `(sequence_number, segment_id)`
  pairs. Sequence gaps, missing manifests, missing event streams, malformed
  records, or missing `segment_id` fields mark telemetry incomplete.
- **Provenance and failure isolation:** Provider-reported and estimated token
  counts are never merged into one total, and unavailable metrics remain `None`.
  Summary persistence failures are isolated and never alter execution or
  verification outcomes.
- **Retrieval API:** Inspect summaries programmatically from `agent.telemetry`
  using `get_execution_summary(state_root, execution_id)`,
  `list_execution_summaries(state_root)`, and
  `get_execution_segments(state_root, execution_id)`.

### Known limitations

- `TelemetryCollector` is **not** independently general-purpose multi-writer
  safe. Shared execution telemetry relies on task-scoped single-writer
  ownership (`StateStore.task_lock`) held by `Orchestrator.run_persistent()`,
  `Orchestrator.recover()`, and `Orchestrator.resume()`. (In standalone
  `Orchestrator.run()`, `execution_started` is emitted immediately before
  `task_lock` acquisition using a fresh `execution_id` not yet written to any
  checkpoint.)
- Monetary cost accounting is not yet established.
- Estimated token usage must not be confused with provider-reported usage.
- Telemetry persistence failures may leave incomplete records or missing
  manifests when underlying storage is unavailable.
- Instrumentation overhead has not yet been comprehensively benchmarked.

## Demos

All demos print JSON and use disposable workspaces unless noted otherwise.

| Command | Provider | What it runs |
| --- | --- | --- |
| `py -m agent demo` | Deterministic | A complete single-task planning, execution, and verification cycle. |
| `py -m agent demo --task normalize` | Deterministic | The whitespace-normalization variant of the single-task demo. |
| `py -m agent multi-round-demo` | Deterministic | Two independently verified requirements through persistent rounds. |
| `py -m agent llm-smoke-test` | Configured Ollama or Gemini | One structured model request; it does not inspect or modify a repository. |
| `py -m agent executor-ollama-smoke` | Ollama | One model-generated executor action and its fixture test. |
| `py -m agent ollama-demo` | Ollama | Full planning, execution, and verification in a temporary repository. |
| `py -m agent ollama-multi-round-demo` | Ollama | Two persistent rounds with provider usage and run-trace output. |

The deterministic demos make no model calls. `multi-round-demo` and the
Ollama multi-round demo report round traces, including verified progress and
available provider usage.

## Ollama setup

Set the local service and model before running any Ollama command:

```powershell
$env:ADA_OLLAMA_HOST = "http://localhost:11434"
$env:ADA_LLM_MODEL = "qwen3:8b"
py -m agent ollama-demo
```

The provider requests JSON-schema-constrained output derived from the plan
models. It records provider-reported token usage when available. Thinking is
disabled by default; set `ADA_OLLAMA_THINK=true` to request it. Ollama's
`message.thinking` trace is kept separate from the JSON action and is never used
as an action fallback. If the API explicitly rejects the thinking option, one
bounded fallback request is sent with thinking disabled and recorded as such.
Context window (`ollama_num_ctx`), sampling (`temperature`), and per-role
overrides are configurable via `AgentConfig`, `ExperimentSpec`, or
`agent.benchmarks.swebench run` CLI flags.

## Gemini setup

Install the optional Google SDK and configure Gemini without source changes:

```powershell
py -m pip install -e ".[gemini]"
$env:ADA_AGENT_PROVIDER = "gemini"
$env:ADA_LLM_MODEL = "gemini-3.6-flash"
$env:ADA_GEMINI_THINKING_LEVEL = "medium"
$env:GEMINI_API_KEY = "<your key>"
py -m agent llm-smoke-test
```

The provider uses Google's official `google-genai` SDK with JSON-mode responses
and no Gemini-side tool execution:

- **API routing:** Defaults to `v1`, automatically routes `-preview` models to
  `v1beta`, and supports explicit `GEMINI_API_VERSION` overrides (`v1` or
  `v1beta`).
- **Retry policy:** Configures SDK `HttpRetryOptions(attempts=1)` with bounded
  application-level exponential backoff for transient HTTP `429`, `503`, and
  `504` errors (`max_retries=5`), failing fast on non-retryable `400`/`404`
  responses.
- **Schema pinning:** Uses `plan_response_schema` (with `maxItems` budget
  bounds) for planning and `action_response_schema` (pinned to the planned
  `action_type` and `expected_files`, with `additionalProperties` stripped for
  Gemini `Schema` compatibility) for executor actions.

Model output and thinking tokens are read from provider usage metadata when
present. Run manifests and telemetry record provider, model, and reasoning
configuration but never include the key. Free-tier Gemini access is limited by
account/project and model and may change; input and output data may be used to
improve Google products under the free tier. Avoid sending repository secrets
or sensitive private code. See Google's
[model catalog](https://ai.google.dev/gemini-api/docs/models),
[rate limits](https://ai.google.dev/gemini-api/docs/rate-limits),
[pricing and data use](https://ai.google.dev/gemini-api/docs/pricing), and
[terms](https://ai.google.dev/gemini-api/docs/terms).

## Configuration

Configuration comes from environment variables. Defaults are chosen for the
deterministic local demos.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ADA_AGENT_PROVIDER` | `deterministic` | Provider selected by the orchestrator: `ollama` or `gemini` for model-backed execution. |
| `ADA_CONTEXT_MODE` | `baseline` | Context compaction mode: `baseline`, `compact`, or `adaptive`. |
| `ADA_OLLAMA_HOST` | `http://localhost:11434` | Ollama HTTP endpoint. |
| `ADA_OLLAMA_THINK` | `false` | Ollama thinking control; defaults off for backward compatibility. |
| `ADA_OLLAMA_NUM_GPU` | `999` | Requests all model layers be offloaded to an available GPU; set `0` to force CPU or a positive layer count to cap offload. |
| `ADA_LLM_MODEL` | provider dependent | Defaults to `qwen3:8b` for Ollama or `gemini-3.6-flash` for Gemini. |
| `ADA_GEMINI_THINKING_LEVEL` | `medium` | Gemini reasoning effort (`low`, `medium`, `high`). |
| `GEMINI_API_KEY` | unset | Gemini Developer API key; never stored in run metadata. |
| `GEMINI_API_VERSION` | unset | Optional Gemini API version override (`v1` or `v1beta`); defaults to `v1`, or `v1beta` for `preview` models. |
| `ADA_GEMINI_TIMEOUT` | `120` | Gemini request timeout in seconds; SDK retries are limited to one attempt. |
| `ADA_ARTIFACTS_DIR` | `<project>/.ada_artifacts` | Root for local runtime, diagnostic, benchmark, and test artifacts. Relative overrides resolve from the project root. |
| `ADA_AGENT_STATE_DIR` | `<artifact-root>/runtime/state` | Directory for task state, checkpoints, journals, and telemetry. Relative overrides resolve from the task workspace. |
| `ADA_AGENT_COMMAND_TIMEOUT` | `30` | Per-command timeout in seconds. |
| `ADA_AGENT_MAX_ROUNDS` | `12` | Maximum persistent rounds. |
| `ADA_AGENT_MAX_REPLANS` | `2` | Maximum plan revisions per round. |
| `ADA_AGENT_MAX_SAFE_RETRIES` | `1` | Maximum safe retries per round. |
| `ADA_AGENT_NO_PROGRESS_THRESHOLD` | `2` | Repeated no-progress threshold before execution stops. |
| `ADA_AGENT_MAX_TOKEN_ESTIMATE` | `20000` | Per-task token budget; provider-reported and estimated usage both count. |

Role-specific overrides (`planner_llm_model`, `executor_llm_model`,
`planner_thinking`, `executor_thinking`, `temperature`, `planner_temperature`,
`executor_temperature`) and `ollama_num_ctx` are configured via `AgentConfig`,
`ExperimentSpec` JSON, or `agent.benchmarks.swebench run` CLI flags rather than
environment variables.

## SWE-bench Verified

### Single-task runs (`agent.benchmarks.swebench`)

The optional `agent.benchmarks.swebench` integration loads only the instance
ID, repository, base commit, and problem statement for the agent. Reference
patches and grading fields remain outside the agent-facing task object. It
clones the repository at the exact base commit into a disposable workspace,
runs the existing `Orchestrator.run_persistent()` path, writes a complete patch
and official prediction JSONL, and keeps internal verification separate from
the later SWE-bench verdict.

Install the optional integration dependencies when ready to run it:

```powershell
py -m pip install -e ".[benchmark]"
```

Run one task and then invoke the official evaluator (the latter starts Docker
grading and is intentionally a separate command):

```powershell
$env:ADA_AGENT_PROVIDER = "ollama"
$env:ADA_LLM_MODEL = "qwen3:8b"
py -m agent.benchmarks.swebench run --instance <instance_id>
py -m agent.benchmarks.swebench evaluate --predictions .ada_artifacts/benchmarks/swebench/runs/<run>/predictions.jsonl --run-id <unique-run-id>
```

By default, run manifests, predictions, patches, state, and cloned task
workspaces are written under `.ada_artifacts/benchmarks/swebench/`. Pass
`--output <directory>` to select a custom run directory; existing non-empty
directories are refused to protect prior results. Dataset files use the
`.ada_artifacts/benchmarks/swebench/datasets/` cache unless a Hugging Face cache
environment variable is set.

Optionally pass `--revision <dataset-revision>` to pin the Hugging Face dataset
revision, plus optional role/sampling flags (`--planner-llm-model`,
`--executor-llm-model`, `--planner-thinking`, `--executor-thinking`,
`--temperature`, `--planner-temperature`, `--executor-temperature`,
`--ollama-num-ctx`). Each run writes `predictions.jsonl`, `model.patch`, and
`run.json`. After evaluation, attach that instance's official `report.json`
while retaining the independent internal result:

```powershell
py -m agent.benchmarks.swebench record-report --manifest .ada_artifacts/benchmarks/swebench/runs/<run>/run.json --report .ada_artifacts/benchmarks/swebench/runs/<run>/logs/run_evaluation/<unique-run-id>/<model-directory>/<instance_id>/report.json
```

### Experiment Trials & Paired Analysis

Run pinned multi-instance experiment cohorts and paired statistical comparisons
using `agent.benchmarks.trials` and `agent.benchmarks.analysis`:

```powershell
py -m agent.benchmarks.trials run --spec <spec.json> [--output <dir>] [--allow-dirty]
py -m agent.benchmarks.analysis summarize --experiment <experiment-dir> [--evaluation <eval-dir>] --output <output-dir>
py -m agent.benchmarks.analysis compare --baseline <baseline-dir> --optimized <optimized-dir> [--baseline-eval <eval-dir>] [--optimized-eval <eval-dir>] --output <output-dir>
```

- **Batch runner (`trials`):** Reads an `ExperimentSpec` JSON file (`experiment_id`,
  `treatment`, `instance_ids`, `provider`, `llm_model`, `max_token_estimate`,
  `max_rounds`, `max_replans`, `context_mode`, `thinking`, `planner_llm_model`,
  `executor_llm_model`, `planner_thinking`, `executor_thinking`, `temperature`,
  `planner_temperature`, `executor_temperature`, `ollama_num_ctx`, `dataset`,
  `dataset_revision`, `repeats`, `allow_dirty_repo`). By default, outputs are
  written to `<artifact-root>/benchmarks/swebench/experiments/<experiment_id>/<treatment>/`
  with `experiment_manifest.json`, combined `predictions.jsonl` (or
  `predictions_trial_<k>.jsonl`), and per-trial `trials/<instance_id>/trial_<k>/`.
- **Cohort summary (`analysis summarize`):** Validates trial manifests and
  telemetry, emitting `trials.json`, `trials.csv`, and `summary.json` into
  `--output`.
- **Paired comparison (`analysis compare`):** Joins matched baseline and
  optimized cohorts, emitting `comparison.json` and `comparison.md` with
  resolution-rate deltas, 95% bootstrap CIs for token reduction, and per-stage
  token attribution.
- **Verification separation:** Host `internal_verified` remains strictly
  separate from official Docker `official_resolved`—when host tests report
  `ENV_UNAVAILABLE`, `internal_verified` stays `False` and `official_resolved` is
  populated only from official SWE-bench evaluation reports.

The dataset loader follows the [official SWE-bench dataset
guide](https://github.com/SWE-bench/SWE-bench/blob/main/docs/guides/datasets.md);
the evaluator CLI and report layout follow the [official evaluation
guide](https://github.com/SWE-bench/SWE-bench/blob/main/docs/guides/evaluation.md).
Local grading requires Docker and substantial disk/RAM/CPU resources; see the
official setup guide before running it. No benchmark evaluation is performed
by the unit tests.

### Paper Artifact Exports

Regenerate the deterministic `frozen_manifest.json`, Markdown/LaTeX tables
(`tables.md`, `tables.tex`), and vector SVG figures (`figures/*.svg`) from
frozen `.ada_artifacts/` cohorts via:

```powershell
.\.venv\Scripts\python.exe scripts/export_paper_artifacts.py --output docs/paper_exports
```

## Testing

The repository configures pytest to use importlib import mode, so the normal
commands work even though unit and integration tests intentionally share some
module basenames.

```powershell
py -m pytest tests/unit -q
py -m pytest tests/integration -q
py -m pytest -q
```

The suite covers planner and executor validation, final verifier authority,
persistent state, replanning boundaries, checkpoint/journal/recovery and task-ownership
behavior, and normalized telemetry persistence and failure isolation.

## Project layout

```text
agent/
  __main__.py              CLI demos and smoke tests
  artifacts.py             artifact root and state path resolution
  cli/                     Typer + Rich interactive CLI, TOML config, live dashboard, and run inspection
  config.py                environment variable configuration loading
  context.py               adaptive context tier resolution
  errors.py                domain and provider exception hierarchy
  models.py                typed plans, budgets, states, and events
  manager.py               MEA round control and bounded contracts
  orchestrator.py          lifecycle coordination
  planner.py               structured plan generation and schema validation
  planning_diagnostic.py   planning-only Gemini diagnostic runner
  executor.py              validated operations, excerpts, and journaling
  verifier.py              AST syntax checks, host test classification, and verification
  replanning.py            bounded replanning control
  recovery.py              checkpoint and journal reconciliation
  benchmarks/              SWE-bench Verified runner, trial batches, and paired analysis
  llm/                     deterministic, Ollama, and Gemini provider adapters
  state/                   persistent progress, checkpoints, and locks
  telemetry/               event logger, normalized collector, and execution summaries
  tools/                   repository and command adapters
tests/
  unit/                    isolated component tests
  integration/             lifecycle and repository-boundary tests
```

## Current scope

AdaLongHorizon supports one local process and one local workspace per task.
It does not implement distributed coordination, multi-agent recovery, or
additional capabilities beyond the local single-agent model. A checkpoint
records the agent's prior knowledge; recovery still rechecks relevant
repository state before it resumes work.
