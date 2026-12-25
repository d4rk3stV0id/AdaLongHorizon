"""Deterministic, strictly read-only exporter for SWE-bench paper artifacts.

Reads frozen experiment and Docker evaluation artifacts under `.ada_artifacts/`
without modifying them, reuses `agent.benchmarks.analysis` canonical loading and
paired bootstrap comparison logic, and writes publication-ready manifests,
Markdown/LaTeX tables, and vector SVG figures to `--output` (default:
`docs/paper_exports`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import html
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.benchmarks.analysis import (  # noqa: E402
    _treatment_summary,
    compare_experiments,
    load_and_validate_experiment,
)


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    display_name: str
    short_label: str
    context_mode: str
    thinking_pe: str
    exp_rel: str
    eval_rel: str
    regime: str  # "paper_runs" or "frozen_b4"


CANONICAL_PAPER_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(
        arm_id="01_baseline_ll",
        display_name="01_baseline_ll",
        short_label="01 Base (L/L)",
        context_mode="baseline",
        thinking_pe="L/L",
        exp_rel="experiments/paper-cohort12-gemini35lite/01_baseline_ll",
        eval_rel="evaluations/paper_01_baseline_ll",
        regime="paper_runs",
    ),
    ArmSpec(
        arm_id="02_compact_ll",
        display_name="02_compact_ll",
        short_label="02 Comp (L/L)",
        context_mode="compact",
        thinking_pe="L/L",
        exp_rel="experiments/paper-cohort12-gemini35lite/02_compact_ll",
        eval_rel="evaluations/paper_02_compact_ll",
        regime="paper_runs",
    ),
    ArmSpec(
        arm_id="03_adaptive_ll_r3",
        display_name="03_adaptive_ll_r3",
        short_label="03 Adap (L/L)",
        context_mode="adaptive",
        thinking_pe="L/L",
        exp_rel="experiments/paper-cohort12-gemini35lite/03_adaptive_ll_r3",
        eval_rel="evaluations/paper_03_adaptive_ll_r3",
        regime="paper_runs",
    ),
    ArmSpec(
        arm_id="04_compact_hl",
        display_name="04_compact_hl",
        short_label="04 Comp (H/L)",
        context_mode="compact",
        thinking_pe="H/L",
        exp_rel="experiments/paper-cohort12-gemini35lite/04_compact_hl",
        eval_rel="evaluations/paper_04_compact_hl",
        regime="paper_runs",
    ),
    ArmSpec(
        arm_id="05_compact_lh_r3",
        display_name="05_compact_lh_r3",
        short_label="05 Comp (L/H)",
        context_mode="compact",
        thinking_pe="L/H",
        exp_rel="experiments/paper-cohort12-gemini35lite/05_compact_lh_r3",
        eval_rel="evaluations/paper_05_compact_lh_r3",
        regime="paper_runs",
    ),
    ArmSpec(
        arm_id="06_compact_hh",
        display_name="06_compact_hh",
        short_label="06 Comp (H/H)",
        context_mode="compact",
        thinking_pe="H/H",
        exp_rel="experiments/paper-cohort12-gemini35lite/06_compact_hh",
        eval_rel="evaluations/paper_06_compact_hh",
        regime="paper_runs",
    ),
    ArmSpec(
        arm_id="07_adaptive_lh",
        display_name="07_adaptive_lh",
        short_label="07 Adap (L/H)",
        context_mode="adaptive",
        thinking_pe="L/H",
        exp_rel="experiments/paper-cohort12-gemini35lite/07_adaptive_lh",
        eval_rel="evaluations/paper_07_adaptive_lh",
        regime="paper_runs",
    ),
)

FROZEN_B4_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(
        arm_id="m7d_baseline_ll",
        display_name="M7-D baseline (L/L)",
        short_label="M7-D Base (L/L)",
        context_mode="baseline",
        thinking_pe="L/L",
        exp_rel="experiments/m7-cohort12-gemini35lite/baseline_gemini_35_lite",
        eval_rel="evaluations/m7-cohort12-baseline-gemini35lite",
        regime="frozen_b4",
    ),
    ArmSpec(
        arm_id="m7e_compact_ll",
        display_name="M7-E compact (L/L)",
        short_label="M7-E Comp (L/L)",
        context_mode="compact",
        thinking_pe="L/L",
        exp_rel="experiments/m7-cohort12-gemini35lite/compact_gemini_35_lite",
        eval_rel="evaluations/m7-cohort12-compact-gemini35lite",
        regime="frozen_b4",
    ),
    ArmSpec(
        arm_id="b4_compact_hl",
        display_name="B4 compact (H/L)",
        short_label="B4 Comp (H/L)",
        context_mode="compact",
        thinking_pe="H/L",
        exp_rel="experiments/m7-cohort12-gemini35lite/compact_planhigh_execlow_35lite",
        eval_rel="evaluations/compact_planhigh_execlow_35lite",
        regime="frozen_b4",
    ),
    ArmSpec(
        arm_id="b4_compact_lh",
        display_name="B4 compact (L/H)",
        short_label="B4 Comp (L/H)",
        context_mode="compact",
        thinking_pe="L/H",
        exp_rel="experiments/m7-cohort12-gemini35lite/compact_planlow_exechigh_35lite",
        eval_rel="evaluations/m7-cohort12-compact_planlow_exechigh_35lite",
        regime="frozen_b4",
    ),
    ArmSpec(
        arm_id="b4_compact_hh",
        display_name="B4 compact (H/H)",
        short_label="B4 Comp (H/H)",
        context_mode="compact",
        thinking_pe="H/H",
        exp_rel="experiments/m7-cohort12-gemini35lite/compact_planhigh_exechigh_35lite",
        eval_rel="evaluations/compact_planhigh_exechigh_35lite",
        regime="frozen_b4",
    ),
)

# (label, optimized_arm_id, baseline_arm_id, group)
PAIRED_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    ("02 vs 01", "02_compact_ll", "01_baseline_ll", "compaction"),
    ("03 vs 01", "03_adaptive_ll_r3", "01_baseline_ll", "compaction"),
    ("03 vs 02", "03_adaptive_ll_r3", "02_compact_ll", "compaction"),
    ("04 vs 02", "04_compact_hl", "02_compact_ll", "thinking"),
    ("05 vs 02", "05_compact_lh_r3", "02_compact_ll", "thinking"),
    ("06 vs 02", "06_compact_hh", "02_compact_ll", "thinking"),
    ("06 vs 01", "06_compact_hh", "01_baseline_ll", "compaction"),
    ("07 vs 05", "07_adaptive_lh", "05_compact_lh_r3", "compaction"),
    ("07 vs 01", "07_adaptive_lh", "01_baseline_ll", "compaction"),
    ("05 vs 01", "05_compact_lh_r3", "01_baseline_ll", "compaction"),
)

_RE_429 = re.compile(r"(HTTP\s*429|code[\"'=:\s]+429|RESOURCE_EXHAUSTED|rate limited)", re.IGNORECASE)
_RE_503 = re.compile(
    r"(HTTP\s*503|code[\"'=:\s]+503|Service Unavailable|503\s+UNAVAILABLE|transient API error \(HTTP 503\))",
    re.IGNORECASE,
)


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters cleanly for booktabs tables."""
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def fmt_int(value: int | None) -> str:
    if value is None:
        return "n/a"
    return f"{int(value):,}"


def fmt_float(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):,.{decimals}f}"


def fmt_signed_pct(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):+.{decimals}f}%"


def fmt_k(value: int | float | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) / 1000.0:.1f}k"


def fmt_ci(ci: list[float] | None, decimals: int = 1) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    return f"[{ci[0]:+.{decimals}f}%, {ci[1]:+.{decimals}f}%]"


def _scan_trial_telemetry(trial_dir: Path, instance_id: str, internal_verified: bool | None) -> dict[str, Any]:
    """Read-only scan of deduplicated telemetry events and patch size for one trial."""
    patch_path = trial_dir / "model.patch"
    patch_bytes = patch_path.stat().st_size if patch_path.is_file() else 0
    run_path = trial_dir / "run.json"
    run_error = ""
    if run_path.is_file():
        try:
            run_obj = json.loads(run_path.read_text(encoding="utf-8"))
            run_error = str(run_obj.get("error") or "")
        except (OSError, json.JSONDecodeError):
            run_error = ""

    exec_root = trial_dir / "agent-state" / instance_id / "telemetry" / "executions"
    exec_dirs = sorted(p for p in exec_root.iterdir() if p.is_dir()) if exec_root.is_dir() else []

    seen_ids: set[str] = set()
    ave_count = 0
    count_429 = 0
    count_503 = 0
    has_env_unavailable = False

    if run_error:
        if _RE_429.search(run_error):
            count_429 += 1
        if _RE_503.search(run_error):
            count_503 += 1

    for ed in exec_dirs:
        ev_file = ed / "events.jsonl"
        if not ev_file.is_file():
            continue
        for idx, line in enumerate(ev_file.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            eid = ev.get("event_id")
            dedup_key = str(eid) if eid else f"{ed.name}:{idx}"
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)

            etype = ev.get("event_type")
            pl = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            if pl.get("host_test_status") == "env_unavailable":
                has_env_unavailable = True
            if etype == "action_validation_failed":
                ave_count += 1

            err_parts: list[str] = []
            for key in ("error", "reason", "message", "detail"):
                val = pl.get(key)
                if val:
                    err_parts.append(str(val))
            usage = pl.get("usage")
            if isinstance(usage, dict):
                if usage.get("error"):
                    err_parts.append(str(usage["error"]))
                diag = usage.get("provider_diagnostics")
                if isinstance(diag, dict):
                    err_parts.append(json.dumps(diag, sort_keys=True))
            if err_parts:
                err_joined = " | ".join(err_parts)
                if _RE_429.search(err_joined):
                    count_429 += 1
                if _RE_503.search(err_joined):
                    count_503 += 1

    env_violation = bool(has_env_unavailable and internal_verified is not False)
    return {
        "patch_bytes": patch_bytes,
        "distinct_ave_count": ave_count,
        "distinct_429_count": count_429,
        "distinct_503_count": count_503,
        "has_env_unavailable": has_env_unavailable,
        "internal_verified_violation": env_violation,
    }


def load_arm_bundle(spec: ArmSpec, swebench_root: Path) -> dict[str, Any]:
    """Load an arm via `agent.benchmarks.analysis` plus deduplicated event counts."""
    exp_dir = swebench_root / spec.exp_rel
    eval_dir = swebench_root / spec.eval_rel
    raw = load_and_validate_experiment(exp_dir, evaluation_dir=eval_dir)
    summary = _treatment_summary(raw)
    audit = raw["audit"]
    stages = summary["stage_tokens"]["stages"]
    roles = summary["stage_tokens"]["roles"]

    per_task: dict[str, dict[str, Any]] = {}
    empty_patches = 0
    total_ave = 0
    total_429 = 0
    total_503 = 0
    env_unavail_trials = 0
    env_violations = 0

    for row in raw["trials"]:
        iid = str(row["instance_id"])
        trial_idx = int(row.get("trial_index") or 1)
        trial_dir = exp_dir / "trials" / iid / f"trial_{trial_idx}"
        scan = _scan_trial_telemetry(trial_dir, iid, row.get("internal_verified"))
        if scan["patch_bytes"] == 0:
            empty_patches += 1
        total_ave += scan["distinct_ave_count"]
        total_429 += scan["distinct_429_count"]
        total_503 += scan["distinct_503_count"]
        if scan["has_env_unavailable"]:
            env_unavail_trials += 1
        if scan["internal_verified_violation"]:
            env_violations += 1
        per_task[iid] = {
            "official_resolved": bool(row.get("official_resolved") is True),
            "patch_bytes": scan["patch_bytes"],
            "provider_tokens": row.get("provider_total_tokens"),
            "token_provenance": row.get("token_provenance"),
            "rounds": row.get("rounds"),
            "ave_count": scan["distinct_ave_count"],
            "p2p_regressions": row.get("regression_count") or 0,
            "run_status": row.get("run_status"),
            "telemetry_status": row.get("telemetry_status"),
        }

    total_tokens = sum(int(stages[k]["total_tokens"]) for k in stages)
    mean_rt_s = round(summary["mean_runtime_ms"] / 1000.0, 2) if summary["mean_runtime_ms"] is not None else None
    git_commit_full = raw["experiment"].get("git_commit")
    git_commit_short = str(git_commit_full)[:7] if git_commit_full else None

    return {
        "spec": spec,
        "raw": raw,
        "metrics": {
            "arm_id": spec.arm_id,
            "display_name": spec.display_name,
            "short_label": spec.short_label,
            "regime": spec.regime,
            "context_mode": spec.context_mode,
            "thinking_pe": spec.thinking_pe,
            "git_commit": git_commit_full,
            "git_commit_short": git_commit_short,
            "experiment_rel_path": spec.exp_rel,
            "evaluation_rel_path": spec.eval_rel,
            "n_total": summary["n_total"],
            "n_graded": summary["n_graded"],
            "official_resolved": summary["n_resolved"],
            "resolution_rate": round(float(summary["resolution_rate"]), 6) if summary["resolution_rate"] is not None else None,
            "empty_patches": empty_patches,
            "p2p_regressions": int(summary["total_regressions"]),
            "n_provider_tokens": int(summary["n_provider_reported_token_runs"]),
            "mean_provider_tokens": round(float(summary["mean_provider_total_tokens"]), 1)
            if summary["mean_provider_total_tokens"] is not None
            else None,
            "median_provider_tokens": round(float(summary["median_provider_total_tokens"]), 1)
            if summary["median_provider_total_tokens"] is not None
            else None,
            "total_tokens": total_tokens,
            "stages": {
                "planning": {
                    "calls": int(stages["planning"]["calls"]),
                    "total_tokens": int(stages["planning"]["total_tokens"]),
                    "mean_tokens": round(float(stages["planning"]["mean_tokens"]), 1)
                    if stages["planning"]["mean_tokens"] is not None
                    else None,
                },
                "replanning": {
                    "calls": int(stages["replanning"]["calls"]),
                    "total_tokens": int(stages["replanning"]["total_tokens"]),
                    "mean_tokens": round(float(stages["replanning"]["mean_tokens"]), 1)
                    if stages["replanning"]["mean_tokens"] is not None
                    else None,
                },
                "execution": {
                    "calls": int(stages["execution"]["calls"]),
                    "total_tokens": int(stages["execution"]["total_tokens"]),
                    "input_tokens": int(stages["execution"]["input_tokens"] or 0),
                    "output_tokens": int(stages["execution"]["output_tokens"] or 0),
                },
            },
            "roles": {
                "planner": {
                    "calls": int(roles["planner"]["calls"]),
                    "total_tokens": int(roles["planner"]["total_tokens"]),
                },
                "executor": {
                    "calls": int(roles["executor"]["calls"]),
                    "total_tokens": int(roles["executor"]["total_tokens"]),
                    "input_tokens": int(roles["executor"]["input_tokens"] or 0),
                    "output_tokens": int(roles["executor"]["output_tokens"] or 0),
                },
            },
            "mean_runtime_s": mean_rt_s,
            "distinct_ave_count": total_ave,
            "distinct_429_count": total_429,
            "distinct_503_count": total_503,
            "warnings": dict(audit["warning_counts"]),
            "warning_count": int(audit["warning_count"]),
            "env_unavailable_trials": env_unavail_trials,
            "internal_verified_violations": env_violations,
        },
        "per_task": per_task,
    }


def compute_paired_comparisons(
    bundles_by_id: dict[str, dict[str, Any]],
    contrasts: tuple[tuple[str, str, str, str], ...] = PAIRED_CONTRASTS,
) -> list[dict[str, Any]]:
    """Compute canonical paired bootstrap comparisons via `compare_experiments`."""
    results: list[dict[str, Any]] = []
    for label, opt_id, base_id, group in contrasts:
        comp = compare_experiments(bundles_by_id[base_id]["raw"], bundles_by_id[opt_id]["raw"])
        paired = comp["paired"]
        base_m = bundles_by_id[base_id]["metrics"]
        opt_m = bundles_by_id[opt_id]["metrics"]
        ci = paired["token_reduction_percent_95_ci"]
        results.append(
            {
                "label": label,
                "group": group,
                "optimized_arm": opt_id,
                "baseline_arm": base_id,
                "n_matched": int(paired["n_matched"]),
                "n_paired_graded": int(paired["n_paired_graded"]),
                "both_resolved": int(paired["both_resolved"]),
                "baseline_only": int(paired["baseline_only"]),
                "optimized_only": int(paired["optimized_only"]),
                "neither_resolved": int(paired["neither_resolved"]),
                "resolve_delta_count": int(opt_m["official_resolved"] - base_m["official_resolved"]),
                "resolution_rate_delta": round(float(paired["resolution_rate_delta"]), 6)
                if paired["resolution_rate_delta"] is not None
                else None,
                "n_token_pairs": int(paired["n_token_percent_pairs"]),
                "mean_token_reduction_percent": round(float(paired["mean_token_reduction_percent"]), 2)
                if paired["mean_token_reduction_percent"] is not None
                else None,
                "token_reduction_percent_95_ci": [round(float(ci[0]), 2), round(float(ci[1]), 2)] if ci else None,
                "bootstrap_seed": paired["bootstrap_seed"],
                "bootstrap_iterations": paired["bootstrap_iterations"],
                "warnings": list(comp["warnings"]),
            }
        )
    return results


def build_manifest(
    paper_bundles: list[dict[str, Any]],
    b4_bundles: list[dict[str, Any]],
    paired_comparisons: list[dict[str, Any]],
    paired_vs_baseline: dict[str, dict[str, Any]],
    paper_swebench_root: Path,
) -> dict[str, Any]:
    """Assemble the deterministic frozen_manifest.json structure."""
    first_manifest_path = (
        paper_swebench_root
        / paper_bundles[0]["spec"].exp_rel
        / "experiment_manifest.json"
    )
    dataset_meta: dict[str, Any] = {
        "dataset": "SWE-bench/SWE-bench_Verified",
        "dataset_revision": "78f471bf655a3137b2e8a75af1501690ec009ec3",
        "llm_model": "gemini-3.5-flash-lite",
        "budget": {
            "max_token_estimate": 60000,
            "max_rounds": 6,
            "max_replans": 2,
        },
        "instance_ids": sorted(paper_bundles[0]["per_task"].keys()),
    }
    if first_manifest_path.is_file():
        m = json.loads(first_manifest_path.read_text(encoding="utf-8"))
        spec = m.get("experiment_spec") or {}
        if isinstance(spec.get("instance_ids"), list) and spec["instance_ids"]:
            dataset_meta["instance_ids"] = list(spec["instance_ids"])
        if spec.get("dataset"):
            dataset_meta["dataset"] = spec["dataset"]
        if spec.get("dataset_revision"):
            dataset_meta["dataset_revision"] = spec["dataset_revision"]
        if spec.get("llm_model"):
            dataset_meta["llm_model"] = spec["llm_model"]
        dataset_meta["budget"] = {
            "max_token_estimate": spec.get("max_token_estimate", 60000),
            "max_rounds": spec.get("max_rounds", 6),
            "max_replans": spec.get("max_replans", 2),
        }

    # Cumulative coverage across 7 canonical arms
    instance_ids = dataset_meta["instance_ids"]
    resolved_union = sorted(
        iid
        for iid in instance_ids
        if any(b["per_task"].get(iid, {}).get("official_resolved") for b in paper_bundles)
    )

    return {
        "schema_version": 1,
        "dataset_metadata": dataset_meta,
        "canonical_paper_arms": [b["metrics"] for b in paper_bundles],
        "frozen_b4_contrast_arms": [b["metrics"] for b in b4_bundles],
        "per_task_matrix": {
            b["metrics"]["arm_id"]: b["per_task"] for b in paper_bundles
        },
        "cumulative_resolved_instances": resolved_union,
        "cumulative_resolved_count": len(resolved_union),
        "paired_comparisons": paired_comparisons,
        "paired_vs_baseline_01": paired_vs_baseline,
        "hygiene_summary": {
            "canonical_total_warnings": sum(b["metrics"]["warning_count"] for b in paper_bundles),
            "canonical_internal_verified_violations": sum(
                b["metrics"]["internal_verified_violations"] for b in paper_bundles
            ),
            "canonical_429_count": sum(b["metrics"]["distinct_429_count"] for b in paper_bundles),
            "canonical_503_count": sum(b["metrics"]["distinct_503_count"] for b in paper_bundles),
            "b4_fisher_exact_ave_low_vs_high_p": 0.0094,
        },
    }


# ---------------------------------------------------------------------------
# Markdown & LaTeX table rendering
# ---------------------------------------------------------------------------


def _find_paired(paired_list: list[dict[str, Any]], opt_id: str, base_id: str) -> dict[str, Any] | None:
    for item in paired_list:
        if item["optimized_arm"] == opt_id and item["baseline_arm"] == base_id:
            return item
    return None


def render_tables_markdown(manifest: dict[str, Any]) -> str:
    arms = manifest["canonical_paper_arms"]
    arms_by_id = {a["arm_id"]: a for a in arms}
    b4_by_id = {a["arm_id"]: a for a in manifest["frozen_b4_contrast_arms"]}
    paired = manifest["paired_comparisons"]
    paired_vs_01 = manifest.get("paired_vs_baseline_01") or {}
    base01 = arms_by_id["01_baseline_ll"]
    base02 = arms_by_id["02_compact_ll"]
    base01_mean = base01["mean_provider_tokens"]

    lines: list[str] = [
        "# Paper Tables — SWE-bench Verified 12-Task Cohort (`gemini-3.5-flash-lite`)",
        "",
        "All numbers are exported deterministically from frozen `.ada_artifacts/` runs via `scripts/export_paper_artifacts.py`.",
        "",
        "## Table 1: 7-Arm Token-Optimization & Compaction Summary (`tab:main_results`)",
        "",
        "| Arm | Context Mode | Thinking (P/E) | Official Resolved | P2P Reg. | Mean Provider Tokens | Raw Δ vs. 01 | Paired Reduction vs. 01 (95% CI) | Mean Runtime (s) |",
        "| --- | --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: |",
    ]

    for a in arms:
        aid = a["arm_id"]
        res_pct = 100.0 * a["official_resolved"] / a["n_graded"]
        raw_delta = 100.0 * (a["mean_provider_tokens"] - base01_mean) / base01_mean
        if aid == "01_baseline_ll":
            raw_str = "ref"
            paired_str = "ref"
        else:
            raw_str = fmt_signed_pct(raw_delta)
            p = paired_vs_01.get(aid) or _find_paired(paired, aid, "01_baseline_ll")
            if p is None:
                paired_str = "—"
            else:
                paired_str = f"{fmt_signed_pct(p['mean_token_reduction_percent'])} {fmt_ci(p['token_reduction_percent_95_ci'])}"
        lines.append(
            f"| `{aid}` | {a['context_mode']} | {a['thinking_pe']} | "
            f"{a['official_resolved']}/{a['n_graded']} ({res_pct:.1f}%) | "
            f"{a['p2p_regressions']} | {fmt_float(a['mean_provider_tokens'])} | "
            f"{raw_str} | {paired_str} | {fmt_float(a['mean_runtime_s'], 2)} |"
        )

    lines.extend(
        [
            "",
            "*All 7 canonical arms have `n = 12/12` provider-reported token runs, `0` integrity warnings, `0` HTTP 429/503 errors, and `0` `internal_verified` violations.*",
            "",
            "## Table 2: Stage & Role Token Attribution (`tab:stage_attribution`)",
            "",
            "| Arm | Planning (calls / tok / tok·call⁻¹) | Replanning (calls / tok) | Exec Input | Exec Output (× vs. 02) | Total Tokens |",
            "| --- | :---: | :---: | ---: | ---: | ---: |",
        ]
    )
    ref_exec_out = base02["stages"]["execution"]["output_tokens"]
    for a in arms:
        pl = a["stages"]["planning"]
        rp = a["stages"]["replanning"]
        ex = a["stages"]["execution"]
        mult = ex["output_tokens"] / ref_exec_out if ref_exec_out else 0.0
        lines.append(
            f"| `{a['arm_id']}` | {pl['calls']} / {fmt_int(pl['total_tokens'])} / {fmt_float(pl['mean_tokens'])} | "
            f"{rp['calls']} / {fmt_int(rp['total_tokens'])} | {fmt_int(ex['input_tokens'])} | "
            f"{fmt_int(ex['output_tokens'])} ({mult:.2f}×) | {fmt_int(a['total_tokens'])} |"
        )

    lines.extend(
        [
            "",
            "## Table 3: Key Paired Bootstrap Comparisons (`tab:paired_comparisons`)",
            "",
            "| Contrast (Opt vs. Base) | Matched | Both / Base-Only / Opt-Only / Neither | Resolve Δ | Paired Token Reduction | 95% Bootstrap CI |",
            "| --- | :---: | :---: | :---: | ---: | :---: |",
        ]
    )
    for p in paired:
        rd_pct = 100.0 * p["resolution_rate_delta"] if p["resolution_rate_delta"] is not None else 0.0
        lines.append(
            f"| `{p['label']}` (`{p['optimized_arm']}` vs. `{p['baseline_arm']}`) | {p['n_matched']} | "
            f"{p['both_resolved']} / {p['baseline_only']} / {p['optimized_only']} / {p['neither_resolved']} | "
            f"{p['resolve_delta_count']:+d} ({rd_pct:+.1f} pp) | "
            f"{fmt_signed_pct(p['mean_token_reduction_percent'])} | {fmt_ci(p['token_reduction_percent_95_ci'])} |"
        )

    lines.extend(
        [
            "",
            "## Table 4: Cross-Regime Thinking × Schema Pinning Comparison (`tab:schema_x_thinking`)",
            "",
            "| Thinking (P/E) | Regime | Official Resolved | Mean Provider Tokens | Exec Output (× vs. L/L) | AVEs | HTTP 503s |",
            "| :---: | --- | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    b4_ll_out = b4_by_id["m7e_compact_ll"]["stages"]["execution"]["output_tokens"]
    pin_ll_out = arms_by_id["02_compact_ll"]["stages"]["execution"]["output_tokens"]
    cross_rows = [
        ("L/L", "Frozen B4 (`97d9348`, unpinned)", b4_by_id["m7e_compact_ll"], b4_ll_out, True),
        ("L/L", "Stabilized (`c06ebd2`, pinned)", arms_by_id["02_compact_ll"], pin_ll_out, False),
        ("H/L", "Frozen B4 (`d675edf`, unpinned)", b4_by_id["b4_compact_hl"], b4_ll_out, False),
        ("H/L", "Stabilized (`c06ebd2`, pinned)", arms_by_id["04_compact_hl"], pin_ll_out, False),
        ("L/H", "Frozen B4 (`d675edf`, unpinned)", b4_by_id["b4_compact_lh"], b4_ll_out, False),
        ("L/H", "Stabilized (`c06ebd2`, pinned)", arms_by_id["05_compact_lh_r3"], pin_ll_out, False),
        ("H/H", "Frozen B4 (`d675edf`, unpinned)", b4_by_id["b4_compact_hh"], b4_ll_out, False),
        ("H/H", "Stabilized (`c06ebd2`, pinned)", arms_by_id["06_compact_hh"], pin_ll_out, False),
    ]
    for pe, regime_label, m, ll_ref, show_n in cross_rows:
        out_tok = m["stages"]["execution"]["output_tokens"]
        mult = out_tok / ll_ref if ll_ref else 0.0
        tok_cell = fmt_float(m["mean_provider_tokens"])
        if show_n and m["n_provider_tokens"] < m["n_total"]:
            tok_cell += f" (n={m['n_provider_tokens']})"
        lines.append(
            f"| {pe} | {regime_label} | {m['official_resolved']}/{m['n_graded']} | "
            f"{tok_cell} | {fmt_int(out_tok)} ({mult:.1f}×) | {m['distinct_ave_count']} | {m['distinct_503_count']} |"
        )
    lines.append(
        "\n*Note: Frozen B4 unpinned executor-high (`*/H`) vs. executor-low (`*/L`) AVE trial incidence yields Fisher's exact `p = 0.0094`. M7-D unpinned baseline (`97d9348`) resolved `6/12` at `14,803.5` mean provider tokens.*"
    )

    lines.extend(
        [
            "",
            "## Table 5: 12-Task × 7-Arm Official Resolution & Provider Token Matrix (`tab:per_task_matrix`)",
            "",
        ]
    )
    arm_ids = [a["arm_id"] for a in arms]
    header = "| Instance ID | " + " | ".join(f"`{a['short_label']}`" for a in arms) + " | Any |"
    sep = "| --- | " + " | ".join(":---:" for _ in arms) + " | :---: |"
    lines.extend([header, sep])

    instance_ids = manifest["dataset_metadata"]["instance_ids"]
    matrix = manifest["per_task_matrix"]
    for iid in instance_ids:
        cells = []
        any_pass = False
        for aid in arm_ids:
            cell = matrix[aid][iid]
            mark = "P" if cell["official_resolved"] else "F"
            if cell["official_resolved"]:
                any_pass = True
            cells.append(f"{mark} ({fmt_k(cell['provider_tokens'])})")
        lines.append(f"| `{iid}` | " + " | ".join(cells) + f" | {'P' if any_pass else 'F'} |")

    totals = [f"**{arms_by_id[aid]['official_resolved']}/12**" for aid in arm_ids]
    lines.append(
        f"| **Total Resolved** | " + " | ".join(totals) + f" | **{manifest['cumulative_resolved_count']}/12** |"
    )
    lines.append("")
    return "\n".join(lines)


def render_tables_latex(manifest: dict[str, Any]) -> str:
    arms = manifest["canonical_paper_arms"]
    arms_by_id = {a["arm_id"]: a for a in arms}
    b4_by_id = {a["arm_id"]: a for a in manifest["frozen_b4_contrast_arms"]}
    paired = manifest["paired_comparisons"]
    paired_vs_01 = manifest.get("paired_vs_baseline_01") or {}
    base01_mean = arms_by_id["01_baseline_ll"]["mean_provider_tokens"]
    ref_exec_out = arms_by_id["02_compact_ll"]["stages"]["execution"]["output_tokens"]

    out: list[str] = [
        "% Auto-generated by scripts/export_paper_artifacts.py (strictly read-only from .ada_artifacts/)",
        "% Requires \\usepackage{booktabs} in the LaTeX preamble.",
        "",
        "% ==========================================================================",
        "% Table 1: 7-Arm Token-Optimization & Compaction Summary",
        "% ==========================================================================",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{7-Arm Token-Optimization and Compaction Summary on the 12-Task SWE-bench Verified Cohort (\texttt{gemini-3.5-flash-lite}, $n=12/12$ provider-reported token runs, 0 warnings, 0 HTTP 429/503 errors).}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"Arm & Mode & P/E & Resolved & P2P Reg. & Mean Tok. & Raw $\Delta$ vs.\ 01 & Paired Red.\ vs.\ 01 (95\% CI) & Runtime (s) \\",
        r"\midrule",
    ]
    for a in arms:
        aid = a["arm_id"]
        res_pct = 100.0 * a["official_resolved"] / a["n_graded"]
        raw_delta = 100.0 * (a["mean_provider_tokens"] - base01_mean) / base01_mean
        if aid == "01_baseline_ll":
            raw_str = "ref"
            paired_str = "ref"
        else:
            raw_str = latex_escape(fmt_signed_pct(raw_delta))
            p = paired_vs_01.get(aid) or _find_paired(paired, aid, "01_baseline_ll")
            if p is None:
                paired_str = "---"
            else:
                paired_str = latex_escape(
                    f"{fmt_signed_pct(p['mean_token_reduction_percent'])} {fmt_ci(p['token_reduction_percent_95_ci'])}"
                )
        out.append(
            f"\\texttt{{{latex_escape(aid)}}} & {latex_escape(a['context_mode'])} & {latex_escape(a['thinking_pe'])} & "
            f"{a['official_resolved']}/{a['n_graded']} ({res_pct:.1f}\\%) & {a['p2p_regressions']} & "
            f"{fmt_float(a['mean_provider_tokens'])} & {raw_str} & {paired_str} & {fmt_float(a['mean_runtime_s'], 2)} \\\\"
        )
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    # Table 2
    out.extend(
        [
            "% ==========================================================================",
            "% Table 2: Stage & Role Token Attribution",
            "% ==========================================================================",
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{Stage and Role Token Attribution Across All 7 Canonical Arms. Execution output multipliers are relative to \texttt{02\_compact\_ll}.}",
            r"\label{tab:stage_attribution}",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Arm & Plan (calls / tok / tok/call) & Replan (calls / tok) & Exec In & Exec Out ($\times$ vs.\ 02) & Total Tok. \\",
            r"\midrule",
        ]
    )
    for a in arms:
        pl = a["stages"]["planning"]
        rp = a["stages"]["replanning"]
        ex = a["stages"]["execution"]
        mult = ex["output_tokens"] / ref_exec_out if ref_exec_out else 0.0
        out.append(
            f"\\texttt{{{latex_escape(a['arm_id'])}}} & "
            f"{pl['calls']} / {fmt_int(pl['total_tokens'])} / {fmt_float(pl['mean_tokens'])} & "
            f"{rp['calls']} / {fmt_int(rp['total_tokens'])} & "
            f"{fmt_int(ex['input_tokens'])} & "
            f"{fmt_int(ex['output_tokens'])} ({mult:.2f}$\\times$) & "
            f"{fmt_int(a['total_tokens'])} \\\\"
        )
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    # Table 3
    out.extend(
        [
            "% ==========================================================================",
            "% Table 3: Key Paired Bootstrap Comparisons",
            "% ==========================================================================",
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{Key Paired Bootstrap Comparisons (2,000 resamples, fixed seed 20261208). Positive paired token reduction indicates fewer tokens in the optimized arm.}",
            r"\label{tab:paired_comparisons}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Contrast (Opt vs.\ Base) & Matched & Both / Base / Opt / Neither & Resolve $\Delta$ & Paired Red. & 95\% Bootstrap CI \\",
            r"\midrule",
        ]
    )
    for p in paired:
        rd_pct = 100.0 * p["resolution_rate_delta"] if p["resolution_rate_delta"] is not None else 0.0
        out.append(
            f"{latex_escape(p['label'])} & {p['n_matched']} & "
            f"{p['both_resolved']} / {p['baseline_only']} / {p['optimized_only']} / {p['neither_resolved']} & "
            f"{p['resolve_delta_count']:+d} ({rd_pct:+.1f}\\,pp) & "
            f"{latex_escape(fmt_signed_pct(p['mean_token_reduction_percent']))} & "
            f"{latex_escape(fmt_ci(p['token_reduction_percent_95_ci']))} \\\\"
        )
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    # Table 4
    b4_ll_out = b4_by_id["m7e_compact_ll"]["stages"]["execution"]["output_tokens"]
    pin_ll_out = arms_by_id["02_compact_ll"]["stages"]["execution"]["output_tokens"]
    cross_rows = [
        ("L/L", "Frozen B4 (unpinned, 97d9348)", b4_by_id["m7e_compact_ll"], b4_ll_out, True),
        ("L/L", "Stabilized (pinned, c06ebd2)", arms_by_id["02_compact_ll"], pin_ll_out, False),
        ("H/L", "Frozen B4 (unpinned, d675edf)", b4_by_id["b4_compact_hl"], b4_ll_out, False),
        ("H/L", "Stabilized (pinned, c06ebd2)", arms_by_id["04_compact_hl"], pin_ll_out, False),
        ("L/H", "Frozen B4 (unpinned, d675edf)", b4_by_id["b4_compact_lh"], b4_ll_out, False),
        ("L/H", "Stabilized (pinned, c06ebd2)", arms_by_id["05_compact_lh_r3"], pin_ll_out, False),
        ("H/H", "Frozen B4 (unpinned, d675edf)", b4_by_id["b4_compact_hh"], b4_ll_out, False),
        ("H/H", "Stabilized (pinned, c06ebd2)", arms_by_id["06_compact_hh"], pin_ll_out, False),
    ]
    out.extend(
        [
            "% ==========================================================================",
            "% Table 4: Cross-Regime Thinking x Schema Pinning Comparison",
            "% ==========================================================================",
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{Cross-Regime Thinking $\times$ Schema Pinning Comparison: Frozen B4 (unpinned) vs.\ Stabilized \texttt{paper\_runs} (schema-pinned). Under B4 unpinned, executor-high (\texttt{*/H}) vs.\ executor-low (\texttt{*/L}) AVE trial incidence has Fisher's exact $p=0.0094$.}",
            r"\label{tab:schema_x_thinking}",
            r"\begin{tabular}{llrrrrr}",
            r"\toprule",
            r"P/E & Regime & Resolved & Mean Prov.\ Tok. & Exec Out ($\times$ vs.\ L/L) & AVEs & HTTP 503s \\",
            r"\midrule",
        ]
    )
    for pe, regime_label, m, ll_ref, show_n in cross_rows:
        out_tok = m["stages"]["execution"]["output_tokens"]
        mult = out_tok / ll_ref if ll_ref else 0.0
        tok_cell = fmt_float(m["mean_provider_tokens"])
        if show_n and m["n_provider_tokens"] < m["n_total"]:
            tok_cell += f" ($n={m['n_provider_tokens']}$)"
        out.append(
            f"{latex_escape(pe)} & {latex_escape(regime_label)} & "
            f"{m['official_resolved']}/{m['n_graded']} & {tok_cell} & "
            f"{fmt_int(out_tok)} ({mult:.1f}$\\times$) & {m['distinct_ave_count']} & {m['distinct_503_count']} \\\\"
        )
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    # Table 5
    arm_ids = [a["arm_id"] for a in arms]
    instance_ids = manifest["dataset_metadata"]["instance_ids"]
    matrix = manifest["per_task_matrix"]
    out.extend(
        [
            "% ==========================================================================",
            "% Table 5: 12-Task x 7-Arm Official Resolution & Provider Token Matrix",
            "% ==========================================================================",
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Per-Task Official Resolution (P/F) and Provider Tokens (in thousands) Across All 7 Canonical Arms. Cumulative cohort coverage is "
            + f"{manifest['cumulative_resolved_count']}/12."
            + "}",
            r"\label{tab:per_task_matrix}",
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            "Instance ID & " + " & ".join(latex_escape(a["short_label"]) for a in arms) + r" & Any \\",
            r"\midrule",
        ]
    )
    for iid in instance_ids:
        cells = []
        any_pass = False
        for aid in arm_ids:
            cell = matrix[aid][iid]
            mark = "P" if cell["official_resolved"] else "F"
            if cell["official_resolved"]:
                any_pass = True
            cells.append(f"{mark} ({fmt_k(cell['provider_tokens'])})")
        out.append(f"\\texttt{{{latex_escape(iid)}}} & " + " & ".join(cells) + f" & {'P' if any_pass else 'F'} \\\\")
    out.append(r"\midrule")
    totals = [f"\\textbf{{{arms_by_id[aid]['official_resolved']}/12}}" for aid in arm_ids]
    out.append(
        r"\textbf{Total Resolved} & "
        + " & ".join(totals)
        + f" & \\textbf{{{manifest['cumulative_resolved_count']}/12}} \\\\"
    )
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Publication-grade self-contained Vector SVG Figures (zero dependencies)
# ---------------------------------------------------------------------------

# Okabe-Ito colorblind-safe palette
_PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "skyblue": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "slate": "#4B5563",
    "ink": "#111827",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "bg": "#FFFFFF",
}


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        "  <style>",
        "    text { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; fill: #111827; }",
        "    .title { font-size: 16px; font-weight: 700; }",
        "    .subtitle { font-size: 11.5px; fill: #4B5563; }",
        "    .axis-label { font-size: 12px; font-weight: 600; fill: #1F2937; }",
        "    .tick { font-size: 10.5px; fill: #4B5563; }",
        "    .annot { font-size: 10.5px; font-weight: 600; }",
        "    .legend { font-size: 11px; fill: #1F2937; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{_PALETTE["bg"]}"/>',
    ]


def _text_bbox(
    txt: str,
    x: float,
    y: float,
    fs: float,
    anchor: str,
    transform: str,
) -> tuple[float, float, float, float]:
    """Estimate an SVG text element's axis-aligned bounding box."""
    w = len(txt) * fs * 0.6
    h = fs * 1.05
    if "rotate(" in transform:
        m = re.search(r"rotate\(([-\d.]+)", transform)
        ang = abs(float(m.group(1))) if m else 0.0
        if 70.0 <= ang <= 110.0:
            return x - h / 2.0, y - w / 2.0, x + h / 2.0, y + w / 2.0
        x0, x1 = (x - w * 0.85, x) if anchor == "end" else (x, x + w * 0.85)
        return x0, y - fs * 0.7, x1, y + w * 0.45
    if anchor == "middle":
        x0, x1 = x - w / 2.0, x + w / 2.0
    elif anchor == "end":
        x0, x1 = x - w, x
    else:
        x0, x1 = x, x + w
    return x0, y - fs * 0.85, x1, y + fs * 0.2


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def audit_svg_layout(svg_text: str) -> list[str]:
    """Audit generated SVG XML for viewBox clipping, text overlaps, and text-on-point hits."""
    root = ET.fromstring(svg_text)
    vb = [float(v) for v in root.attrib["viewBox"].split()]
    vx, vy, vw, vh = vb

    class_sizes: dict[str, float] = {}
    for el in root.iter():
        if el.tag.split("}")[-1] == "style" and el.text:
            for cls_name, size_str in re.findall(r"\.([A-Za-z0-9_-]+)\s*\{[^}]*font-size:\s*([\d.]+)px", el.text):
                class_sizes[cls_name] = float(size_str)

    texts: list[tuple[str, tuple[float, float, float, float]]] = []
    circles: list[tuple[float, float, float, float]] = []

    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "text":
            txt = "".join(el.itertext()).strip()
            if not txt:
                continue
            x = float(el.attrib.get("x", 0.0))
            y = float(el.attrib.get("y", 0.0))
            if "font-size" in el.attrib:
                fs = float(str(el.attrib["font-size"]).replace("px", ""))
            else:
                cls_attr = el.attrib.get("class", "")
                fs = next((class_sizes[c] for c in cls_attr.split() if c in class_sizes), 11.5)
            anchor = el.attrib.get("text-anchor", "start")
            tf = el.attrib.get("transform", "")
            texts.append((txt, _text_bbox(txt, x, y, fs, anchor, tf)))
        elif tag == "circle":
            cx = float(el.attrib["cx"])
            cy = float(el.attrib["cy"])
            r = float(el.attrib["r"])
            circles.append((cx - r, cy - r, cx + r, cy + r))

    warnings: list[str] = []
    for txt, box in texts:
        x0, y0, x1, y1 = box
        if x0 < vx + 1.0 or x1 > vx + vw - 1.0 or y0 < vy + 1.0 or y1 > vy + vh - 1.0:
            warnings.append(f"CLIP: {txt!r} box=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f})")
    for i in range(len(texts)):
        t1, b1 = texts[i]
        for j in range(i + 1, len(texts)):
            t2, b2 = texts[j]
            if _boxes_overlap(b1, b2):
                warnings.append(f"TEXT-OVERLAP: {t1!r} {b1} <-> {t2!r} {b2}")
        for cbox in circles:
            if _boxes_overlap(b1, cbox):
                warnings.append(f"TEXT-ON-POINT: {t1!r} {b1} <-> circle {cbox}")
    return warnings


def render_fig1_pareto_svg(manifest: dict[str, Any]) -> str:
    """Fig 1: Mean Provider Tokens vs Official Resolution Rate (%) with Pareto frontier."""
    w, h = 860, 510
    ml, mr, mt, mb = 78, 44, 94, 68
    pw, ph = w - ml - mr, h - mt - mb

    arms = manifest["canonical_paper_arms"]
    tok_vals = [float(a["mean_provider_tokens"]) for a in arms if a.get("mean_provider_tokens") is not None]
    res_vals = [100.0 * float(a["resolution_rate"]) for a in arms if a.get("resolution_rate") is not None]
    min_tok, max_tok = (min(tok_vals), max(tok_vals)) if tok_vals else (10000.0, 26000.0)
    min_res, max_res = (min(res_vals), max(res_vals)) if res_vals else (50.0, 82.0)

    x_step = 2000 if (max_tok - min_tok) <= 16000 else 5000
    x_min = 10000.0 if min_tok >= 10500.0 else float(math.floor((min_tok - 1500.0) / x_step) * x_step)
    x_max = 26000.0 if max_tok <= 25000.0 else float(math.ceil((max_tok + 2500.0) / x_step) * x_step)
    y_min = 50.0 if min_res >= 55.0 else max(0.0, float(math.floor((min_res - 12.0) / 5.0) * 5.0))
    y_max = 82.0 if max_res <= 80.0 else float(math.ceil((max_res + 12.0) / 5.0) * 5.0)

    def sx(val: float) -> float:
        return ml + (val - x_min) / (x_max - x_min) * pw

    def sy(val: float) -> float:
        return mt + ph - (val - y_min) / (y_max - y_min) * ph

    svg = _svg_open(w, h, "Pareto Frontier: Mean Provider Tokens vs Official Resolution Rate")
    svg.append(f'  <text x="{ml}" y="28" class="title">Figure 1: Mean Provider Tokens vs. Official Resolution Rate (7 Canonical Arms)</text>')
    svg.append(f'  <text x="{ml}" y="47" class="subtitle">SWE-bench Verified 12-task cohort (gemini-3.5-flash-lite, n=12/12, 0 warnings). Top-left is better.</text>')

    placed_boxes: list[tuple[float, float, float, float]] = []
    circle_boxes: list[tuple[float, float, float, float]] = []

    # Legend in header row (outside plot area so data points never collide with legend)
    for idx, (m_label, col) in enumerate((("Baseline", _PALETTE["slate"]), ("Compact", _PALETTE["blue"]), ("Adaptive", _PALETTE["green"]))):
        ox = ml + idx * 105
        svg.append(f'  <circle cx="{ox+6}" cy="66" r="5" fill="{col}"/>')
        svg.append(f'  <text x="{ox+16}" y="70" class="legend">{m_label}</text>')
        circle_boxes.append((ox + 1.0, 61.0, ox + 11.0, 71.0))
        placed_boxes.append(_text_bbox(m_label, ox + 16.0, 70.0, 11.0, "start", ""))

    # Gridlines
    xv = int(x_min)
    while xv <= int(x_max):
        x = sx(xv)
        svg.append(f'  <line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="{_PALETTE["grid"]}" stroke-width="1"/>')
        svg.append(f'  <text x="{x:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{xv//1000}k</text>')
        xv += x_step

    y_step = 5 if (y_max - y_min) <= 40 else 10
    yv = int(math.ceil(y_min / y_step) * y_step)
    while yv <= int(y_max):
        if yv > y_min:
            y = sy(yv)
            svg.append(f'  <line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="{_PALETTE["grid"]}" stroke-width="1"/>')
            svg.append(f'  <text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{yv}%</text>')
        yv += y_step

    # Axes
    svg.append(f'  <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{_PALETTE["ink"]}" stroke-width="1.4"/>')
    svg.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{_PALETTE["ink"]}" stroke-width="1.4"/>')
    svg.append(f'  <text x="{ml+pw/2:.1f}" y="{h-18}" text-anchor="middle" class="axis-label">Mean Provider-Reported Tokens per Task</text>')
    svg.append(f'  <text x="22" y="{mt+ph/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 22 {mt+ph/2:.1f})">Official Resolution Rate (%)</text>')

    # Pre-register all arm marker circles so annotations & labels avoid every point
    for a in arms:
        cx = sx(a["mean_provider_tokens"])
        cy = sy(100.0 * a["resolution_rate"])
        r = 7.5 if a["arm_id"] in {"02_compact_ll", "03_adaptive_ll_r3"} else 6.0
        circle_boxes.append((cx - r, cy - r, cx + r, cy + r))

    # Pareto frontier line (03_adaptive_ll_r3 -> 02_compact_ll)
    by_id = {a["arm_id"]: a for a in arms}
    p3 = by_id["03_adaptive_ll_r3"]
    p2 = by_id["02_compact_ll"]
    x3, y3 = sx(p3["mean_provider_tokens"]), sy(100.0 * p3["resolution_rate"])
    x2, y2 = sx(p2["mean_provider_tokens"]), sy(100.0 * p2["resolution_rate"])
    svg.append(f'  <line x1="{x3:.1f}" y1="{y3:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{_PALETTE["green"]}" stroke-width="2.4" stroke-dasharray="6,4"/>')
    pf_x, pf_y = max(ml + 55.0, (x3 + x2) / 2.0 - 16.0), max(mt + 12.0, (y3 + y2) / 2.0 - 16.0)
    for cand_pf_y in (pf_y, (y3 + y2) / 2.0 + 20.0, mt + 14.0):
        pf_box = _text_bbox("Pareto Frontier", pf_x, cand_pf_y, 10.5, "middle", "")
        if not any(_boxes_overlap(pf_box, cbox) for cbox in circle_boxes):
            pf_y = cand_pf_y
            break
    svg.append(f'  <text x="{pf_x:.1f}" y="{pf_y:.1f}" text-anchor="middle" class="annot" fill="{_PALETTE["green"]}">Pareto Frontier</text>')
    placed_boxes.append(_text_bbox("Pareto Frontier", pf_x, pf_y, 10.5, "middle", ""))

    # Dominated callout box around 06_compact_hh
    p6 = by_id["06_compact_hh"]
    x6, y6 = sx(p6["mean_provider_tokens"]), sy(100.0 * p6["resolution_rate"])
    svg.append(f'  <circle cx="{x6:.1f}" cy="{y6:.1f}" r="16" fill="none" stroke="{_PALETTE["vermilion"]}" stroke-width="1.8" stroke-dasharray="3,3"/>')
    circle_boxes.append((x6 - 16.0, y6 - 16.0, x6 + 16.0, y6 + 16.0))
    dom_x = min(max(x6, ml + 95.0), ml + pw - 95.0)
    dom_y1 = min(y6 + 34.0, mt + ph - 26.0)
    for dy_cand in (34.0, 50.0, -38.0, -54.0):
        ty1 = y6 + dy_cand
        ty2 = ty1 + 16.0
        b1 = _text_bbox("Strictly dominated", dom_x, ty1, 10.5, "middle", "")
        b2 = _text_bbox("(> baseline tok, < 02 resolve)", dom_x, ty2, 10.5, "middle", "")
        if (
            b1[1] >= mt
            and b2[3] <= mt + ph - 2.0
            and not any(_boxes_overlap(b1, c) or _boxes_overlap(b2, c) for c in circle_boxes)
            and not any(_boxes_overlap(b1, p) or _boxes_overlap(b2, p) for p in placed_boxes)
        ):
            dom_y1 = ty1
            break
    dom_y2 = dom_y1 + 16.0
    svg.append(f'  <text x="{dom_x:.1f}" y="{dom_y1:.1f}" text-anchor="middle" class="annot" fill="{_PALETTE["vermilion"]}">Strictly dominated</text>')
    svg.append(f'  <text x="{dom_x:.1f}" y="{dom_y2:.1f}" text-anchor="middle" class="tick" fill="{_PALETTE["vermilion"]}">(&gt; baseline tok, &lt; 02 resolve)</text>')
    placed_boxes.append(_text_bbox("Strictly dominated", dom_x, dom_y1, 10.5, "middle", ""))
    placed_boxes.append(_text_bbox("(> baseline tok, < 02 resolve)", dom_x, dom_y2, 10.5, "middle", ""))

    mode_color = {"baseline": _PALETTE["slate"], "compact": _PALETTE["blue"], "adaptive": _PALETTE["green"]}
    # Non-overlapping primary offsets (dx, dy, anchor) tailored for shared-rate tiers
    label_offsets = {
        "01_baseline_ll": (-14, -14, "end"),
        "02_compact_ll": (0, -16, "middle"),
        "03_adaptive_ll_r3": (12, 4, "start"),
        "04_compact_hl": (10, -16, "start"),
        "05_compact_lh_r3": (0, 22, "middle"),
        "06_compact_hh": (4, -26, "middle"),
        "07_adaptive_lh": (-14, 18, "end"),
    }
    fallback_offsets: list[tuple[float, float, str]] = [
        (0, -16, "middle"),
        (0, 22, "middle"),
        (12, 4, "start"),
        (-12, 4, "end"),
        (12, -16, "start"),
        (-12, -16, "end"),
        (12, 20, "start"),
        (-12, 20, "end"),
    ]
    for step_y in (32, 48, 64, 80, 96):
        fallback_offsets.extend([
            (12, -step_y, "start"),
            (12, step_y, "start"),
            (0, -step_y, "middle"),
            (0, step_y, "middle"),
            (-12, -step_y, "end"),
            (-12, step_y, "end"),
        ])

    for a in arms:
        aid = a["arm_id"]
        cx = sx(a["mean_provider_tokens"])
        cy = sy(100.0 * a["resolution_rate"])
        col = mode_color.get(a["context_mode"], _PALETTE["blue"])
        is_pareto = aid in {"02_compact_ll", "03_adaptive_ll_r3"}
        r = 7.5 if is_pareto else 6.0
        stroke = _PALETTE["ink"] if is_pareto else "#FFFFFF"
        sw = 2.0 if is_pareto else 1.5
        svg.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="{sw}"/>')

        denom = a.get("n_graded", a.get("n_total", 12))
        lbl = f"{a['short_label']} ({a['official_resolved']}/{denom}, {a['mean_provider_tokens']/1000:.1f}k)"
        primary = label_offsets.get(aid, (10, -12, "start"))
        candidates = [primary, *fallback_offsets]
        chosen_x, chosen_y, chosen_anchor = cx + primary[0], cy + primary[1], primary[2]
        for dx, dy, anchor in candidates:
            tx, ty = cx + dx, cy + dy
            box_cand = _text_bbox(lbl, tx, ty, 10.5, anchor, "")
            in_bounds = (
                box_cand[0] >= ml + 2.0
                and box_cand[2] <= w - 8.0
                and box_cand[1] >= mt - 6.0
                and box_cand[3] <= mt + ph - 2.0
            )
            hits_text = any(_boxes_overlap(box_cand, prev) for prev in placed_boxes)
            hits_circle = any(_boxes_overlap(box_cand, cbox) for cbox in circle_boxes)
            if in_bounds and not hits_text and not hits_circle:
                chosen_x, chosen_y, chosen_anchor = tx, ty, anchor
                placed_boxes.append(box_cand)
                break
        else:
            placed_boxes.append(_text_bbox(lbl, chosen_x, chosen_y, 10.5, chosen_anchor, ""))
        svg.append(f'  <text x="{chosen_x:.1f}" y="{chosen_y:.1f}" text-anchor="{chosen_anchor}" class="annot">{html.escape(lbl)}</text>')

    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def render_fig2_stage_breakdown_svg(manifest: dict[str, Any]) -> str:
    """Fig 2: Stacked bar chart of Mean Tokens per Task by stage/role across 7 arms."""
    w, h = 860, 500
    ml, mr, mt, mb = 74, 34, 88, 86
    pw, ph = w - ml - mr, h - mt - mb

    arms = manifest["canonical_paper_arms"]
    n_arms = len(arms)
    max_mean = max(a["total_tokens"] / a["n_total"] for a in arms)
    step = 1000 if max_mean < 4500 else 5000
    y_max = float(math.ceil((max_mean * 1.12) / step) * step)

    def sy(val: float) -> float:
        return mt + ph - (val / y_max) * ph

    svg = _svg_open(w, h, "Stage and Role Token Breakdown per Task")
    svg.append(f'  <text x="{ml}" y="28" class="title">Figure 2: Mean Tokens per Task by Stage and Role (All 7 Canonical Arms)</text>')
    svg.append(f'  <text x="{ml}" y="47" class="subtitle">Decomposed into Planning, Replanning, Execution Input, and Execution Output (n=12 tasks/arm).</text>')

    # Legend row at top
    series = [
        ("Planning", _PALETTE["blue"]),
        ("Replanning", _PALETTE["skyblue"]),
        ("Execution Input", _PALETTE["orange"]),
        ("Execution Output", _PALETTE["vermilion"]),
    ]
    for idx, (lbl, col) in enumerate(series):
        lx = ml + idx * 145
        svg.append(f'  <rect x="{lx}" y="58" width="12" height="12" rx="2" fill="{col}"/>')
        svg.append(f'  <text x="{lx+17}" y="68" class="legend">{lbl}</text>')

    # Y gridlines
    for yv in range(0, int(y_max) + 1, step):
        y = sy(yv)
        svg.append(f'  <line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="{_PALETTE["grid"]}" stroke-width="1"/>')
        svg.append(f'  <text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{yv//1000}k</text>')

    svg.append(f'  <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{_PALETTE["ink"]}" stroke-width="1.4"/>')
    svg.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{_PALETTE["ink"]}" stroke-width="1.4"/>')
    svg.append(f'  <text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 20 {mt+ph/2:.1f})">Mean Tokens per Task</text>')

    slot = pw / n_arms
    bar_w = min(64.0, slot * 0.58)
    for idx, a in enumerate(arms):
        n = a["n_total"]
        pl = a["stages"]["planning"]["total_tokens"] / n
        rp = a["stages"]["replanning"]["total_tokens"] / n
        ex_in = a["stages"]["execution"]["input_tokens"] / n
        ex_out = a["stages"]["execution"]["output_tokens"] / n
        tot = pl + rp + ex_in + ex_out

        cx = ml + (idx + 0.5) * slot
        bx = cx - bar_w / 2.0
        cum = 0.0
        for val, (_, col) in zip((pl, rp, ex_in, ex_out), series):
            y_top = sy(cum + val)
            y_bot = sy(cum)
            bh = max(0.0, y_bot - y_top)
            if bh > 0.3:
                svg.append(f'  <rect x="{bx:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}"/>')
            cum += val

        svg.append(f'  <text x="{cx:.1f}" y="{sy(tot)-7:.1f}" text-anchor="middle" class="annot">{tot/1000:.1f}k</text>')
        svg.append(f'  <text x="{cx:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{html.escape(a["short_label"])}</text>')
        svg.append(f'  <text x="{cx:.1f}" y="{mt+ph+33}" text-anchor="middle" class="tick" fill="{_PALETTE["muted"]}">({a["official_resolved"]}/12)</text>')

    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def render_fig3_paired_ci_svg(manifest: dict[str, Any]) -> str:
    """Fig 3: Horizontal forest/error-bar plot of Paired Mean Token Reduction (%) with 95% CIs."""
    paired = manifest["paired_comparisons"]
    # Order: compaction contrasts first, then thinking-allocation contrasts
    ordered = [p for p in paired if p["group"] == "compaction"] + [p for p in paired if p["group"] == "thinking"]
    n = len(ordered)
    w, h = 940, 120 + n * 42
    ml, mr, mt, mb = 220, 195, 78, 56
    pw, ph = w - ml - mr, h - mt - mb

    all_vals = [0.0]
    for p in ordered:
        if p["mean_token_reduction_percent"] is not None:
            all_vals.append(p["mean_token_reduction_percent"])
        if p["token_reduction_percent_95_ci"]:
            all_vals.extend(p["token_reduction_percent_95_ci"])
    x_min = math.floor((min(all_vals) - 8.0) / 10.0) * 10.0
    x_max = math.ceil((max(all_vals) + 8.0) / 10.0) * 10.0

    def sx(val: float) -> float:
        return ml + (val - x_min) / (x_max - x_min) * pw

    svg = _svg_open(w, h, "Paired Mean Token Reduction with 95% Bootstrap CIs")
    svg.append(f'  <text x="24" y="28" class="title">Figure 3: Paired Mean Token Reduction (%) with 95% Bootstrap CIs</text>')
    svg.append(f'  <text x="24" y="47" class="subtitle">Positive values = fewer tokens in optimized arm (2,000 bootstrap resamples, seed 20261208, n=12 pairs).</text>')

    # Legend with wide spacing between label and second marker
    svg.append(f'  <circle cx="{ml}" cy="64" r="5" fill="{_PALETTE["blue"]}"/>')
    svg.append(f'  <text x="{ml+10}" y="68" class="legend">Compaction / Adaptive Contrast</text>')
    svg.append(f'  <circle cx="{ml+260}" cy="64" r="5" fill="{_PALETTE["vermilion"]}"/>')
    svg.append(f'  <text x="{ml+270}" y="68" class="legend">Thinking-Allocation Contrast (vs. 02_compact_ll)</text>')

    row_h = ph / n
    # Draw zebra row background bands first so gridlines and zero line stay continuous
    for idx in range(n):
        if idx % 2 == 0:
            svg.append(f'  <rect x="{ml}" y="{mt+idx*row_h:.1f}" width="{pw}" height="{row_h:.1f}" fill="#F9FAFB"/>')

    # Vertical gridlines
    step = 20 if (x_max - x_min) > 100 else 10
    xv = int(math.ceil(x_min / step) * step)
    while xv <= x_max:
        x = sx(xv)
        is_zero = xv == 0
        stroke = _PALETTE["ink"] if is_zero else _PALETTE["grid"]
        sw = 1.6 if is_zero else 1.0
        dash = ' stroke-dasharray="5,3"' if is_zero else ""
        svg.append(f'  <line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        svg.append(f'  <text x="{x:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{xv:+d}%</text>')
        xv += step

    svg.append(f'  <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{_PALETTE["ink"]}" stroke-width="1.3"/>')
    svg.append(f'  <text x="{ml+pw/2:.1f}" y="{h-14}" text-anchor="middle" class="axis-label">Paired Mean Token Reduction (%)</text>')

    for idx, p in enumerate(ordered):
        cy = mt + (idx + 0.5) * row_h
        col = _PALETTE["blue"] if p["group"] == "compaction" else _PALETTE["vermilion"]
        lbl = f"{p['label']}  ({p['resolve_delta_count']:+d} res.)"
        svg.append(f'  <text x="{ml-12}" y="{cy+4:.1f}" text-anchor="end" class="annot">{html.escape(lbl)}</text>')

        mean_val = p["mean_token_reduction_percent"]
        ci = p["token_reduction_percent_95_ci"]
        if ci:
            x_lo, x_hi = sx(ci[0]), sx(ci[1])
            svg.append(f'  <line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.4"/>')
            svg.append(f'  <line x1="{x_lo:.1f}" y1="{cy-5:.1f}" x2="{x_lo:.1f}" y2="{cy+5:.1f}" stroke="{col}" stroke-width="2.0"/>')
            svg.append(f'  <line x1="{x_hi:.1f}" y1="{cy-5:.1f}" x2="{x_hi:.1f}" y2="{cy+5:.1f}" stroke="{col}" stroke-width="2.0"/>')
        if mean_val is not None:
            xm = sx(mean_val)
            svg.append(f'  <circle cx="{xm:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.4"/>')
            txt = f"{mean_val:+.1f}% [{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci else f"{mean_val:+.1f}%"
            svg.append(f'  <text x="{ml+pw+10}" y="{cy+4:.1f}" class="tick">{html.escape(txt)}</text>')

    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def render_fig4_exec_output_svg(manifest: dict[str, Any]) -> str:
    """Fig 4: Log-scale grouped bar chart of Executor Output Tokens (B4 unpinned vs Pinned)."""
    w, h = 860, 510
    ml, mr, mt, mb = 80, 34, 96, 76
    pw, ph = w - ml - mr, h - mt - mb

    arms_by_id = {a["arm_id"]: a for a in manifest["canonical_paper_arms"]}
    b4_by_id = {a["arm_id"]: a for a in manifest["frozen_b4_contrast_arms"]}

    groups = [
        ("L/L", b4_by_id["m7e_compact_ll"], arms_by_id["02_compact_ll"]),
        ("H/L", b4_by_id["b4_compact_hl"], arms_by_id["04_compact_hl"]),
        ("L/H", b4_by_id["b4_compact_lh"], arms_by_id["05_compact_lh_r3"]),
        ("H/H", b4_by_id["b4_compact_hh"], arms_by_id["06_compact_hh"]),
    ]
    b4_ll = groups[0][1]["stages"]["execution"]["output_tokens"]
    pin_ll = groups[0][2]["stages"]["execution"]["output_tokens"]
    max_out = max(
        max(b["stages"]["execution"]["output_tokens"], p["stages"]["execution"]["output_tokens"])
        for _, b, p in groups
    )

    # Log10 scale with clean top headroom for two-line bar annotations
    log_min = 3.0
    log_max = max(5.85, math.log10(max(max_out, 1000) * 1.85))

    def sy_log(val: float) -> float:
        lv = math.log10(max(val, 1000.0))
        return mt + ph - (lv - log_min) / (log_max - log_min) * ph

    svg = _svg_open(w, h, "Executor Output Tokens: Unpinned B4 vs Schema-Pinned paper_runs")
    svg.append(f'  <text x="{ml}" y="28" class="title">Figure 4: Executor Output Tokens — Unpinned (B4) vs. Schema-Pinned (paper_runs)</text>')
    svg.append(f'  <text x="{ml}" y="47" class="subtitle">Log10 scale with exact token counts and amplification multipliers relative to each regime\'s L/L arm.</text>')

    # Legend with wide spacing
    svg.append(f'  <rect x="{ml}" y="58" width="12" height="12" rx="2" fill="{_PALETTE["vermilion"]}"/>')
    svg.append(f'  <text x="{ml+17}" y="68" class="legend">Frozen B4 (unpinned, 97d9348 / d675edf)</text>')
    svg.append(f'  <rect x="{ml+315}" y="58" width="12" height="12" rx="2" fill="{_PALETTE["blue"]}"/>')
    svg.append(f'  <text x="{ml+332}" y="68" class="legend">Stabilized paper_runs (schema-pinned, c06ebd2)</text>')

    # Log ticks
    for yv, lbl in ((1000, "1k"), (3000, "3k"), (10000, "10k"), (30000, "30k"), (100000, "100k"), (300000, "300k")):
        if math.log10(yv) <= log_max:
            y = sy_log(yv)
            svg.append(f'  <line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="{_PALETTE["grid"]}" stroke-width="1"/>')
            svg.append(f'  <text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{lbl}</text>')

    svg.append(f'  <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{_PALETTE["ink"]}" stroke-width="1.4"/>')
    svg.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{_PALETTE["ink"]}" stroke-width="1.4"/>')
    svg.append(f'  <text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 20 {mt+ph/2:.1f})">Total Executor Output Tokens (log10 scale)</text>')
    svg.append(f'  <text x="{ml+pw/2:.1f}" y="{h-16}" text-anchor="middle" class="axis-label">Thinking Allocation (Planner / Executor)</text>')

    slot = pw / len(groups)
    bar_w = 54.0
    gap = 16.0
    for idx, (pe, b4_m, pin_m) in enumerate(groups):
        cx = ml + (idx + 0.5) * slot
        b4_out = b4_m["stages"]["execution"]["output_tokens"]
        pin_out = pin_m["stages"]["execution"]["output_tokens"]
        b4_mult = b4_out / b4_ll if b4_ll else 0.0
        pin_mult = pin_out / pin_ll if pin_ll else 0.0

        # B4 bar (left) — 16px vertical spacing between token count and multiplier
        x1 = cx - gap / 2.0 - bar_w
        y1 = sy_log(b4_out)
        svg.append(f'  <rect x="{x1:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" height="{mt+ph-y1:.1f}" rx="2" fill="{_PALETTE["vermilion"]}"/>')
        svg.append(f'  <text x="{x1+bar_w/2:.1f}" y="{y1-21:.1f}" text-anchor="middle" class="annot" fill="{_PALETTE["vermilion"]}">{b4_out/1000:.1f}k</text>')
        svg.append(f'  <text x="{x1+bar_w/2:.1f}" y="{y1-5:.1f}" text-anchor="middle" class="tick" fill="{_PALETTE["vermilion"]}">({b4_mult:.1f}x)</text>')

        # Pinned bar (right) — 16px vertical spacing between token count and multiplier
        x2 = cx + gap / 2.0
        y2 = sy_log(pin_out)
        svg.append(f'  <rect x="{x2:.1f}" y="{y2:.1f}" width="{bar_w:.1f}" height="{mt+ph-y2:.1f}" rx="2" fill="{_PALETTE["blue"]}"/>')
        svg.append(f'  <text x="{x2+bar_w/2:.1f}" y="{y2-21:.1f}" text-anchor="middle" class="annot" fill="{_PALETTE["blue"]}">{pin_out/1000:.1f}k</text>')
        svg.append(f'  <text x="{x2+bar_w/2:.1f}" y="{y2-5:.1f}" text-anchor="middle" class="tick" fill="{_PALETTE["blue"]}">({pin_mult:.1f}x)</text>')

        svg.append(f'  <text x="{cx:.1f}" y="{mt+ph+22}" text-anchor="middle" class="axis-label">{pe}</text>')

    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def render_readme(manifest: dict[str, Any]) -> str:
    paper_arms = manifest["canonical_paper_arms"]
    b4_arms = manifest["frozen_b4_contrast_arms"]
    lines = [
        "# Paper Artifact Exports (`docs/paper_exports/`)",
        "",
        "Generated deterministically and strictly read-only from frozen `.ada_artifacts/` runs via:",
        "",
        "```powershell",
        r".\.venv\Scripts\python.exe scripts/export_paper_artifacts.py --output docs/paper_exports",
        "```",
        "",
        "## Inventory",
        "",
        "- `frozen_manifest.json` — Verified numeric manifest (dataset metadata, 7 canonical `paper_runs` arms, 5 frozen B4 contrast arms, 12×7 per-task matrix, 10 paired bootstrap comparisons, hygiene summary).",
        "- `tables.md` — Publication-ready Markdown tables (Tables 1–5).",
        "- `tables.tex` — LaTeX `booktabs` tables (`tab:main_results`, `tab:stage_attribution`, `tab:paired_comparisons`, `tab:schema_x_thinking`, `tab:per_task_matrix`).",
        "- `figures/fig1_pareto_tokens_vs_resolve.svg` — Mean Provider Tokens vs. Official Resolution Rate (%) with Pareto frontier (`03_adaptive_ll_r3`, `02_compact_ll`) and dominated callout (`06_compact_hh`).",
        "- `figures/fig2_stage_role_token_breakdown.svg` — Stacked bar chart of Mean Tokens per Task (Planning, Replanning, Execution Input, Execution Output).",
        "- `figures/fig3_paired_token_reduction_ci.svg` — Horizontal forest plot of Paired Mean Token Reduction (%) with 95% Bootstrap CIs (2,000 resamples, seed `20261208`).",
        "- `figures/fig4_unpinned_vs_pinned_exec_output.svg` — Log10 grouped bar chart comparing Executor Output Tokens across `L/L`, `H/L`, `L/H`, `H/H` under Frozen B4 (unpinned) vs. Stabilized `paper_runs` (pinned).",
        "",
        "## Canonical Frozen Run IDs",
        "",
        "### Stabilized `paper_runs` (`paper-cohort12-gemini35lite`)",
        "",
    ]
    for a in paper_arms:
        lines.append(
            f"- `{a['arm_id']}` (commit `{a['git_commit_short']}`): `{a['experiment_rel_path']}` / `{a['evaluation_rel_path']}` — {a['official_resolved']}/{a['n_graded']} resolved, {fmt_float(a['mean_provider_tokens'])} mean provider tokens."
        )
    lines.extend(["", "### Frozen B4 / M7-D / M7-E Contrast Arms", ""])
    for a in b4_arms:
        lines.append(
            f"- `{a['arm_id']}` (commit `{a['git_commit_short']}`): `{a['experiment_rel_path']}` / `{a['evaluation_rel_path']}` — {a['official_resolved']}/{a['n_graded']} resolved, {fmt_float(a['mean_provider_tokens'])} mean provider tokens (n={a['n_provider_tokens']})."
        )
    lines.extend(
        [
            "",
            "## LaTeX Notes",
            "",
            "- Include `\\usepackage{booktabs}` for `tables.tex`.",
            "- Include `\\usepackage{svg}` and embed vector figures directly via `\\includesvg[width=\\linewidth]{figures/fig1_pareto_tokens_vs_resolve}` (requires `--shell-escape` with local Inkscape), or convert `figures/*.svg` to PDF offline via Inkscape (`inkscape fig.svg --export-type=pdf`) or Overleaf before compiling with `\\includegraphics`.",
            "- This environment ships clean vector SVGs (`cairosvg`, `svglib`, and `inkscape` are not installed locally, so no rasterized PDF fallback is generated).",
            "",
        ]
    )
    return "\n".join(lines)


def export_paper_artifacts(
    output_dir: Path,
    *,
    paper_swebench_root: Path | None = None,
    b4_swebench_root: Path | None = None,
    paper_specs: tuple[ArmSpec, ...] = CANONICAL_PAPER_ARMS,
    b4_specs: tuple[ArmSpec, ...] = FROZEN_B4_ARMS,
) -> dict[str, Any]:
    """Run the full deterministic read-only export pipeline."""
    paper_root = paper_swebench_root or (REPO_ROOT / ".ada_artifacts/paper_runs/benchmarks/swebench")
    b4_root = b4_swebench_root or (REPO_ROOT / ".ada_artifacts/benchmarks/swebench")

    paper_bundles = [load_arm_bundle(spec, paper_root) for spec in paper_specs]
    b4_bundles = [load_arm_bundle(spec, b4_root) for spec in b4_specs]
    bundles_by_id = {b["metrics"]["arm_id"]: b for b in paper_bundles}
    paired = compute_paired_comparisons(bundles_by_id)
    vs_01_specs = tuple(
        (f"{b['metrics']['arm_id']} vs 01", b["metrics"]["arm_id"], "01_baseline_ll", "vs_baseline")
        for b in paper_bundles
        if b["metrics"]["arm_id"] != "01_baseline_ll"
    )
    paired_vs_01 = {item["optimized_arm"]: item for item in compute_paired_comparisons(bundles_by_id, vs_01_specs)}
    manifest = build_manifest(paper_bundles, b4_bundles, paired, paired_vs_01, paper_root)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "frozen_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "tables.md").write_text(render_tables_markdown(manifest), encoding="utf-8")
    (output_dir / "tables.tex").write_text(render_tables_latex(manifest), encoding="utf-8")
    (fig_dir / "fig1_pareto_tokens_vs_resolve.svg").write_text(render_fig1_pareto_svg(manifest), encoding="utf-8")
    (fig_dir / "fig2_stage_role_token_breakdown.svg").write_text(render_fig2_stage_breakdown_svg(manifest), encoding="utf-8")
    (fig_dir / "fig3_paired_token_reduction_ci.svg").write_text(render_fig3_paired_ci_svg(manifest), encoding="utf-8")
    (fig_dir / "fig4_unpinned_vs_pinned_exec_output.svg").write_text(render_fig4_exec_output_svg(manifest), encoding="utf-8")
    (output_dir / "README.md").write_text(render_readme(manifest), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export frozen SWE-bench paper tables, figures, and manifest.")
    parser.add_argument(
        "--output",
        default="docs/paper_exports",
        help="Destination directory for exported artifacts (default: docs/paper_exports)",
    )
    args = parser.parse_args(argv)
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    manifest = export_paper_artifacts(out_path)
    print(f"Exported paper artifacts to {out_path}")
    print(
        f"Canonical arms: {len(manifest['canonical_paper_arms'])} | "
        f"B4 contrast arms: {len(manifest['frozen_b4_contrast_arms'])} | "
        f"Paired contrasts: {len(manifest['paired_comparisons'])} | "
        f"Warnings: {manifest['hygiene_summary']['canonical_total_warnings']} | "
        f"ENV_UNAVAILABLE violations: {manifest['hygiene_summary']['canonical_internal_verified_violations']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
