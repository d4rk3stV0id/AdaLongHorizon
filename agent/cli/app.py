"""Typer + Rich CLI application for AdaLongHorizon (Milestone C)."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Optional

import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from ..artifacts import artifact_root
from ..models import AgentConfig, IssueSpec, Lifecycle
from ..orchestrator import Orchestrator
from ..state.progress import ProgressStatus
from .config_io import (
    DEFAULT_PRESET,
    PRESETS,
    USER_CONFIG_FIELDS,
    ConfigError,
    environment_readiness,
    resolve_agent_config,
    validate_agent_config_dict,
    write_config_toml,
)
from .dashboard import LiveRunDashboard
from .inspector import (
    InspectionError,
    inspect_execution,
    list_executions,
    render_inspection,
    render_status_table,
    resolve_state_root,
)

app = typer.Typer(
    name="ada-cli",
    help="Configurable Rich CLI for AdaLongHorizon runs, configuration, inspection, and benchmarks.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    add_completion=False,
)
config_app = typer.Typer(
    help="Show, validate, or interactively generate ada.toml configuration.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
benchmark_app = typer.Typer(
    help="Thin wrappers around pinned SWE-bench trial and analysis commands.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
app.add_typer(config_app, name="config")
app.add_typer(benchmark_app, name="benchmark")


def _console() -> Console:
    return Console(soft_wrap=True, safe_box=True)


def _err_console() -> Console:
    return Console(stderr=True, soft_wrap=True, safe_box=True)


def _emit_error(message: str, *, json_output: bool = False, code: int = 1) -> None:
    if json_output:
        typer.echo(json.dumps({"success": False, "error": message}, indent=2))
    else:
        _err_console().print(f"[bold red][ERROR][/bold red] {message}")
    raise typer.Exit(code=code)


def _apply_thinking_override(
    overrides: dict[str, Any],
    *,
    thinking: Optional[str],
    planner_thinking: Optional[str],
    executor_thinking: Optional[str],
    workspace: str,
    config_path: Optional[str],
    preset: Optional[str],
) -> None:
    """Resolve generic --thinking into provider-appropriate fields before final validation."""
    if thinking is None:
        return
    base_cfg, _ = resolve_agent_config(
        workspace,
        config_path=config_path,
        cli_overrides={k: v for k, v in overrides.items() if v is not None},
        preset=preset,
    )
    if base_cfg.provider == "gemini":
        overrides["gemini_thinking_level"] = thinking.strip().lower()
        if preset is not None:
            if planner_thinking is None and "planner_thinking" in PRESETS[preset]:
                overrides["planner_thinking"] = overrides["gemini_thinking_level"]
            if executor_thinking is None and "executor_thinking" in PRESETS[preset]:
                overrides["executor_thinking"] = overrides["gemini_thinking_level"]
    elif base_cfg.provider == "ollama":
        norm = thinking.strip().lower()
        if norm in {"true", "1", "yes", "on"}:
            overrides["ollama_think"] = True
        elif norm in {"false", "0", "no", "off"}:
            overrides["ollama_think"] = False
        else:
            raise ConfigError(
                "--thinking for ollama must be true/false/on/off (or use --planner-thinking / --executor-thinking)"
            )


def _config_to_dict(cfg: AgentConfig) -> dict[str, Any]:
    data = asdict(cfg)
    return data


@app.command("run")
def run_command(
    objective: str = typer.Argument(..., help="Task objective or issue description to execute."),
    workspace: str = typer.Option(".", "--workspace", "-w", help="Target workspace path."),
    task_id: Optional[str] = typer.Option(None, "--task-id", help="Optional explicit issue/task identifier."),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Path to TOML/JSON config file."),
    preset: Optional[str] = typer.Option(
        None,
        "--preset",
        help=f"Named preset ({', '.join(PRESETS)}).",
    ),
    provider: Optional[str] = typer.Option(None, "--provider", help="Provider: deterministic, ollama, or gemini."),
    model: Optional[str] = typer.Option(None, "--model", help="Primary LLM model."),
    planner_model: Optional[str] = typer.Option(None, "--planner-model", help="Planner role model override."),
    executor_model: Optional[str] = typer.Option(None, "--executor-model", help="Executor role model override."),
    context_mode: Optional[str] = typer.Option(None, "--context-mode", help="Context mode: baseline, compact, adaptive."),
    thinking: Optional[str] = typer.Option(None, "--thinking", help="Provider thinking setting."),
    planner_thinking: Optional[str] = typer.Option(None, "--planner-thinking", help="Planner thinking override."),
    executor_thinking: Optional[str] = typer.Option(None, "--executor-thinking", help="Executor thinking override."),
    temperature: Optional[float] = typer.Option(None, "--temperature", help="Shared sampling temperature."),
    ollama_host: Optional[str] = typer.Option(None, "--ollama-host", help="Ollama server URL."),
    ollama_num_ctx: Optional[int] = typer.Option(None, "--ollama-num-ctx", help="Ollama num_ctx window."),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Token budget estimate cap."),
    max_rounds: Optional[int] = typer.Option(None, "--max-rounds", help="Maximum MEA rounds."),
    max_replans: Optional[int] = typer.Option(None, "--max-replans", help="Maximum replans."),
    state_dir: Optional[str] = typer.Option(None, "--state-dir", help="State/telemetry directory."),
    single_round: bool = typer.Option(False, "--single-round", help="Run a single round via Orchestrator.run()."),
    no_live: bool = typer.Option(False, "--no-live", help="Disable rich.live.Live; use concise line logs."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Resolve and print config, then exit without running."),
) -> None:
    """Run an agent task with live Rich telemetry or dry-run configuration preview."""
    overrides: dict[str, Any] = {
        "provider": provider,
        "llm_model": model,
        "planner_llm_model": planner_model,
        "executor_llm_model": executor_model,
        "context_mode": context_mode,
        "planner_thinking": planner_thinking,
        "executor_thinking": executor_thinking,
        "temperature": temperature,
        "ollama_host": ollama_host,
        "ollama_num_ctx": ollama_num_ctx,
        "max_token_estimate": max_tokens,
        "max_rounds": max_rounds,
        "max_replans": max_replans,
        "state_dir": state_dir,
    }
    try:
        _apply_thinking_override(
            overrides,
            thinking=thinking,
            planner_thinking=planner_thinking,
            executor_thinking=executor_thinking,
            workspace=workspace,
            config_path=config,
            preset=preset,
        )
        resolved_config, provenance = resolve_agent_config(
            workspace,
            config_path=config,
            cli_overrides=overrides,
            preset=preset,
        )
    except ConfigError as exc:
        _emit_error(str(exc), json_output=json_output, code=2)

    if dry_run:
        if json_output:
            typer.echo(json.dumps({
                "dry_run": True,
                "objective": objective,
                "config": _config_to_dict(resolved_config),
                "provenance": provenance,
            }, indent=2))
        else:
            console = _console()
            table = Table(title="Dry Run -- Resolved Configuration", box=box.ASCII)
            table.add_column("Field", style="bold cyan", no_wrap=True)
            table.add_column("Value")
            table.add_column("Source", no_wrap=True)
            cfg_dict = _config_to_dict(resolved_config)
            table.add_row("workspace", str(cfg_dict["workspace"]), provenance.get("workspace", "default"))
            for key in USER_CONFIG_FIELDS:
                table.add_row(key, str(cfg_dict[key]), provenance.get(key, "default"))
            console.print(table)
        raise typer.Exit(code=0)

    ws_path = Path(resolved_config.workspace)
    if not ws_path.is_dir():
        _emit_error(f"Workspace directory does not exist: {ws_path}", json_output=json_output, code=1)

    title = (objective.splitlines()[0].strip() if objective.splitlines() else "")[:80] or "CLI task"
    issue_kwargs: dict[str, Any] = {"title": title, "description": objective}
    if task_id is not None:
        issue_kwargs["issue_id"] = task_id
    issue = IssueSpec(**issue_kwargs)

    console = _console()
    dashboard = LiveRunDashboard(
        resolved_config,
        console=console,
        no_live=no_live,
        json_output=json_output,
    )
    orchestrator = Orchestrator(resolved_config, on_event=dashboard.handle_event)

    final_status = "unknown"
    rounds_completed = 0
    completed = False

    try:
        with dashboard:
            if single_round:
                state, observations = orchestrator.run(issue)
                final_status = state.status.value.lower()
                rounds_completed = 1
                ver = state.transient.get("verification_result")
                verified = bool(isinstance(ver, dict) and ver.get("verified") is True)
                if isinstance(ver, dict):
                    dashboard.verification_status = ver.get("status")
                    dashboard.host_test_status = ver.get("host_test_status")
                    dashboard.static_check_passed = ver.get("static_check_passed")
                completed = state.status == Lifecycle.COMPLETED and verified
            else:
                progress, round_results = orchestrator.run_persistent(issue)
                final_status = progress.status.value.lower()
                rounds_completed = len(round_results)
                if round_results:
                    last_state = round_results[-1][0]
                    ver = last_state.transient.get("verification_result")
                    if isinstance(ver, dict):
                        dashboard.verification_status = ver.get("status")
                        dashboard.host_test_status = ver.get("host_test_status")
                        dashboard.static_check_passed = ver.get("static_check_passed")
                completed = progress.status == ProgressStatus.COMPLETED and dashboard.internal_verified
    except Exception as exc:
        _emit_error(f"Run failed: {type(exc).__name__}: {exc}", json_output=json_output, code=1)

    summary_payload = dashboard.to_summary_dict(
        final_status=final_status,
        rounds_completed=rounds_completed,
    )
    summary_payload["success"] = completed

    if json_output:
        typer.echo(json.dumps(summary_payload, indent=2))
    else:
        dashboard.render_final_summary(
            final_status=final_status,
            rounds_completed=rounds_completed,
        )

    raise typer.Exit(code=0 if completed else 1)


@config_app.command("show")
def config_show(
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace directory."),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Explicit config file path."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Show effective AgentConfig values, provenance, and redacted environment readiness."""
    try:
        cfg, provenance = resolve_agent_config(workspace, config_path=config)
    except ConfigError as exc:
        _emit_error(str(exc), json_output=json_output, code=1)

    readiness = environment_readiness(cfg)
    cfg_dict = _config_to_dict(cfg)

    if json_output:
        typer.echo(json.dumps({
            "config": cfg_dict,
            "provenance": provenance,
            "environment": readiness,
        }, indent=2))
        return

    console = _console()
    table = Table(title="Effective AgentConfig", box=box.ASCII)
    table.add_column("Field", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_column("Source", no_wrap=True)

    table.add_row("workspace", str(cfg_dict["workspace"]), provenance.get("workspace", "default"))
    for key in USER_CONFIG_FIELDS:
        table.add_row(key, str(cfg_dict[key]), provenance.get(key, "default"))
    console.print(table)

    env_table = Table(title="Environment Readiness", box=box.ASCII)
    env_table.add_column("Check", style="bold cyan", no_wrap=True)
    env_table.add_column("Status / Value")
    env_table.add_row("GEMINI_API_KEY", str(readiness["gemini_api_key"]))
    env_table.add_row(
        "ADA_ARTIFACTS_DIR",
        f"{readiness['ada_artifacts_dir']} ({readiness['ada_artifacts_dir_source']})",
    )
    console.print(env_table)


@config_app.command("wizard")
def config_wizard(
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace directory."),
    output: str = typer.Option("ada.toml", "--output", "-o", help="Output TOML path."),
    preset: Optional[str] = typer.Option(
        None,
        "--preset",
        help=f"Initial preset ({', '.join(PRESETS)}).",
    ),
) -> None:
    """Interactively build and write a clean UTF-8 (no BOM) ada.toml config file."""
    console = _console()
    if preset is not None and preset not in PRESETS:
        _emit_error(f"Unknown preset '{preset}'. Choose from: {', '.join(PRESETS)}", code=1)

    preset_choices = [*PRESETS.keys(), "custom"]
    default_choice = preset or DEFAULT_PRESET
    chosen_preset = Prompt.ask(
        "Select configuration preset",
        choices=preset_choices,
        default=default_choice,
        console=console,
    )

    seed: dict[str, Any] = dict(PRESETS.get(chosen_preset, {}))
    default_provider = str(seed.get("provider", "gemini"))
    provider = Prompt.ask(
        "Provider",
        choices=["gemini", "ollama", "deterministic"],
        default=default_provider,
        console=console,
    )

    default_model = str(seed.get("llm_model") or ("gemini-3.6-flash" if provider == "gemini" else "qwen3:8b"))
    llm_model = Prompt.ask("Primary LLM model", default=default_model, console=console).strip()

    values: dict[str, Any] = {
        "provider": provider,
        "llm_model": llm_model,
    }

    if provider == "gemini":
        default_level = str(seed.get("gemini_thinking_level", "medium"))
        values["gemini_thinking_level"] = Prompt.ask(
            "Default Gemini thinking level",
            choices=["low", "medium", "high"],
            default=default_level,
            console=console,
        )
    elif provider == "ollama":
        values["ollama_think"] = Confirm.ask(
            "Enable Ollama thinking mode?",
            default=bool(seed.get("ollama_think", False)),
            console=console,
        )
        default_ctx = int(seed.get("ollama_num_ctx") or 16384)
        values["ollama_num_ctx"] = IntPrompt.ask(
            "Ollama context window (num_ctx)",
            default=default_ctx,
            console=console,
        )
        if "temperature" in seed:
            values["temperature"] = seed["temperature"]

    has_role_seed = any(
        key in seed for key in ("planner_llm_model", "executor_llm_model", "planner_thinking", "executor_thinking")
    )
    configure_roles = Confirm.ask(
        "Configure separate Planner/Executor models or thinking levels?",
        default=has_role_seed,
        console=console,
    )
    if configure_roles:
        planner_m = Prompt.ask(
            "Planner model (blank = primary)",
            default=str(seed.get("planner_llm_model") or ""),
            console=console,
        ).strip()
        executor_m = Prompt.ask(
            "Executor model (blank = primary)",
            default=str(seed.get("executor_llm_model") or ""),
            console=console,
        ).strip()
        if planner_m:
            values["planner_llm_model"] = planner_m
        if executor_m:
            values["executor_llm_model"] = executor_m

        if provider == "gemini":
            values["planner_thinking"] = Prompt.ask(
                "Planner thinking level",
                choices=["low", "medium", "high"],
                default=str(seed.get("planner_thinking") or values.get("gemini_thinking_level", "low")),
                console=console,
            )
            values["executor_thinking"] = Prompt.ask(
                "Executor thinking level",
                choices=["low", "medium", "high"],
                default=str(seed.get("executor_thinking") or values.get("gemini_thinking_level", "low")),
                console=console,
            )
        elif provider == "ollama":
            p_think = Prompt.ask(
                "Planner thinking (blank=default, false/true/low/medium/high)",
                default=str(seed.get("planner_thinking") or ""),
                console=console,
            ).strip()
            e_think = Prompt.ask(
                "Executor thinking (blank=default, false/true/low/medium/high)",
                default=str(seed.get("executor_thinking") or ""),
                console=console,
            ).strip()
            if p_think:
                values["planner_thinking"] = p_think
            if e_think:
                values["executor_thinking"] = e_think

    values["context_mode"] = Prompt.ask(
        "Context mode",
        choices=["compact", "adaptive", "baseline"],
        default=str(seed.get("context_mode", "compact")),
        console=console,
    )
    values["max_token_estimate"] = IntPrompt.ask(
        "Max token budget estimate",
        default=int(seed.get("max_token_estimate", 60000)),
        console=console,
    )
    values["max_rounds"] = IntPrompt.ask(
        "Max rounds",
        default=int(seed.get("max_rounds", 6)),
        console=console,
    )
    values["max_replans"] = IntPrompt.ask(
        "Max replans",
        default=int(seed.get("max_replans", 2)),
        console=console,
    )

    try:
        validate_agent_config_dict({"workspace": str(Path(workspace).resolve()), **values})
    except ConfigError as exc:
        _emit_error(str(exc), code=1)

    preview = Table(title="Configuration Preview", box=box.ASCII)
    preview.add_column("Field", style="bold cyan", no_wrap=True)
    preview.add_column("Value")
    for key, val in values.items():
        preview.add_row(key, str(val))
    console.print(preview)

    out_path = Path(output).expanduser()
    if not out_path.is_absolute():
        out_path = Path(workspace).resolve() / out_path

    if not Confirm.ask(f"Write configuration to {out_path}?", default=True, console=console):
        console.print("[yellow]Aborted without writing config file.[/yellow]")
        raise typer.Exit(code=0)

    try:
        written = write_config_toml(
            out_path,
            values,
            comment_header=f"AdaLongHorizon configuration (preset={chosen_preset})",
        )
    except ConfigError as exc:
        _emit_error(str(exc), code=1)

    console.print(f"[green][PASS][/green] Wrote configuration to {written}")


@config_app.command("validate")
def config_validate(
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace directory."),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Explicit config file path."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON validation report."),
) -> None:
    """Validate configuration schema, workspace path, and provider env readiness offline."""
    checks: list[dict[str, str]] = []
    ws_path = Path(workspace).resolve()
    if ws_path.is_dir():
        checks.append({"check": "workspace", "status": "PASS", "detail": str(ws_path)})
    else:
        checks.append({"check": "workspace", "status": "ERROR", "detail": f"Directory not found: {ws_path}"})

    cfg: AgentConfig | None = None
    try:
        cfg, provenance = resolve_agent_config(ws_path, config_path=config)
        src_desc = config or (str(ws_path / "ada.toml") if (ws_path / "ada.toml").is_file() else "defaults/env")
        checks.append({
            "check": "config_schema",
            "status": "PASS",
            "detail": f"Valid AgentConfig (provider={cfg.provider}, model={cfg.llm_model}, source={src_desc})",
        })
        if cfg.provider == "gemini":
            readiness = environment_readiness(cfg)
            if readiness["gemini_api_key"] == "set":
                checks.append({"check": "gemini_api_key", "status": "PASS", "detail": "GEMINI_API_KEY is set"})
            else:
                checks.append({
                    "check": "gemini_api_key",
                    "status": "WARN",
                    "detail": "GEMINI_API_KEY is unset (required for live gemini runs)",
                })
        else:
            checks.append({
                "check": "provider_readiness",
                "status": "PASS",
                "detail": f"Provider '{cfg.provider}' does not require GEMINI_API_KEY",
            })
    except ConfigError as exc:
        checks.append({"check": "config_schema", "status": "ERROR", "detail": str(exc)})

    has_error = any(item["status"] == "ERROR" for item in checks)
    if json_output:
        typer.echo(json.dumps({"valid": not has_error, "checks": checks}, indent=2))
    else:
        console = _console()
        table = Table(title="Configuration Validation", box=box.ASCII)
        table.add_column("Check", style="bold cyan", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Detail")
        for item in checks:
            st = item["status"]
            label = f"[green]{st}[/green]" if st == "PASS" else (f"[yellow]{st}[/yellow]" if st == "WARN" else f"[red]{st}[/red]")
            table.add_row(item["check"], label, item["detail"])
        console.print(table)

    raise typer.Exit(code=1 if has_error else 0)


@app.command("status")
def status_command(
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace directory."),
    state_dir: Optional[str] = typer.Option(None, "--state-dir", help="Override state directory."),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Optional config file."),
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum executions to display."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List recent execution telemetry summaries (read-only)."""
    try:
        state_root = resolve_state_root(workspace, state_dir=state_dir, config_path=config)
    except ConfigError as exc:
        _emit_error(str(exc), json_output=json_output, code=1)

    rows = list_executions(state_root, limit=limit)
    if json_output:
        typer.echo(json.dumps({"state_root": str(state_root), "executions": rows}, indent=2))
        return
    render_status_table(_console(), rows, state_root)


@app.command("inspect")
def inspect_command(
    execution_id: Optional[str] = typer.Argument(None, help="Full or prefix execution ID."),
    latest: bool = typer.Option(False, "--latest", help="Inspect the most recent execution."),
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace directory."),
    state_dir: Optional[str] = typer.Option(None, "--state-dir", help="Override state directory."),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Optional config file."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Inspect one execution's overview, stage/role token attribution, and event timeline."""
    try:
        state_root = resolve_state_root(workspace, state_dir=state_dir, config_path=config)
        report = inspect_execution(state_root, execution_id, latest=latest)
    except (ConfigError, InspectionError) as exc:
        _emit_error(str(exc), json_output=json_output, code=1)

    if json_output:
        typer.echo(json.dumps(report, indent=2))
        return
    render_inspection(_console(), report)


def _resolve_benchmark_dirs(root: Path) -> tuple[Path, Path, Path]:
    nested = root / "benchmarks" / "swebench"
    base = nested if nested.is_dir() else root
    return base / "specs", base / "experiments", base / "evaluations"


@benchmark_app.command("list")
def benchmark_list(
    artifacts_dir: Optional[str] = typer.Option(None, "--artifacts-dir", help="Artifacts root directory."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON listing."),
) -> None:
    """List available SWE-bench specs, experiments, and evaluations (read-only)."""
    root = Path(artifacts_dir).expanduser().resolve() if artifacts_dir else artifact_root()
    specs_dir, exps_dir, evals_dir = _resolve_benchmark_dirs(root)

    specs = sorted(p.name for p in specs_dir.glob("*.json")) if specs_dir.is_dir() else []
    experiments = sorted(p.name for p in exps_dir.iterdir() if p.is_dir()) if exps_dir.is_dir() else []
    evaluations = sorted(p.name for p in evals_dir.iterdir() if p.is_dir()) if evals_dir.is_dir() else []

    if json_output:
        typer.echo(json.dumps({
            "artifacts_root": str(root),
            "specs_dir": str(specs_dir),
            "experiments_dir": str(exps_dir),
            "evaluations_dir": str(evals_dir),
            "specs": specs,
            "experiments": experiments,
            "evaluations": evaluations,
        }, indent=2))
        return

    console = _console()
    for title, directory, items in (
        ("Specs", specs_dir, specs),
        ("Experiments", exps_dir, experiments),
        ("Evaluations", evals_dir, evaluations),
    ):
        table = Table(title=f"{title} ({directory})", box=box.ASCII)
        table.add_column("Name", style="cyan")
        if items:
            for item in items:
                table.add_row(item)
        else:
            table.add_row("(none)")
        console.print(table)


@benchmark_app.command("run")
def benchmark_run(
    spec: str = typer.Option(..., "--spec", help="Path to ExperimentSpec JSON file."),
    output: Optional[str] = typer.Option(None, "--output", help="Output experiment directory."),
    allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Allow running with dirty git worktree."),
) -> None:
    """Run a pinned SWE-bench experiment spec via agent.benchmarks.trials."""
    from ..benchmarks import swebench, trials

    try:
        loaded = trials.ExperimentSpec.from_json(spec)
        if allow_dirty and not loaded.allow_dirty_repo:
            loaded = replace(loaded, allow_dirty_repo=True)
        manifest_path = trials.run_experiment_batch(loaded, output)
    except (ValueError, swebench.SWEbenchIntegrationError, OSError) as exc:
        _emit_error(str(exc), code=1)

    _console().print(f"[green][PASS][/green] Experiment manifest written to {manifest_path}")


@benchmark_app.command("summarize")
def benchmark_summarize(
    experiment: str = typer.Option(..., "--experiment", help="Experiment cohort directory."),
    evaluation: Optional[str] = typer.Option(None, "--evaluation", help="Optional SWE-bench evaluation dir."),
    output: str = typer.Option(..., "--output", help="Empty/new output directory."),
) -> None:
    """Validate and summarize one SWE-bench experiment cohort via agent.benchmarks.analysis."""
    from ..benchmarks import analysis

    try:
        out_dir = analysis._claim_output_dir(output)
        result = analysis.load_and_validate_experiment(experiment, evaluation)
        analysis._write_json(out_dir / "trials.json", result["trials"])
        analysis._write_trials_csv(out_dir / "trials.csv", result["trials"])
        analysis._write_json(
            out_dir / "summary.json",
            {
                "experiment": result["experiment"],
                "audit": result["audit"],
                "treatment": analysis._treatment_summary(result),
            },
        )
    except (analysis.ExperimentAnalysisError, ValueError, OSError) as exc:
        _emit_error(str(exc), code=1)

    _console().print(f"[green][PASS][/green] Cohort summary written to {out_dir}")


@benchmark_app.command("compare")
def benchmark_compare(
    baseline: str = typer.Option(..., "--baseline", help="Baseline experiment directory."),
    optimized: str = typer.Option(..., "--optimized", help="Optimized experiment directory."),
    baseline_eval: Optional[str] = typer.Option(None, "--baseline-eval", help="Baseline evaluation directory."),
    optimized_eval: Optional[str] = typer.Option(None, "--optimized-eval", help="Optimized evaluation directory."),
    output: str = typer.Option(..., "--output", help="Empty/new output directory."),
) -> None:
    """Compare paired baseline and optimized cohorts via agent.benchmarks.analysis."""
    from ..benchmarks import analysis

    try:
        out_dir = analysis._claim_output_dir(output)
        base_res = analysis.load_and_validate_experiment(baseline, baseline_eval)
        opt_res = analysis.load_and_validate_experiment(optimized, optimized_eval)
        comparison = analysis.compare_experiments(base_res, opt_res)
        analysis._write_json(out_dir / "comparison.json", comparison)
        (out_dir / "comparison.md").write_text(analysis._comparison_markdown(comparison), encoding="utf-8")
    except (analysis.ExperimentAnalysisError, ValueError, OSError) as exc:
        _emit_error(str(exc), code=1)

    _console().print(f"[green][PASS][/green] Comparison report written to {out_dir}")


def main() -> int:
    """Entry point for `ada-cli` and `python -m agent.cli`."""
    try:
        app()
        return 0
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
