"""Offline unit tests for scripts/export_paper_artifacts.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def _load_exporter_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "export_paper_artifacts.py"
    spec = importlib.util.spec_from_file_location("export_paper_artifacts", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_arm(
    swebench_root: Path,
    arm_spec,
    instances: list[tuple[str, bool, int, int, int, int]],
    *,
    git_commit: str = "c06ebd2cc860d1552eb9defa315b15f1e0f177ce",
) -> None:
    """Create minimal canonical experiment + evaluation fixtures for one arm.

    Each tuple in `instances` is:
        (instance_id, resolved, plan_tok, exec_in, exec_out, ave_count)
    """
    exp_dir = swebench_root / arm_spec.exp_rel
    eval_dir = swebench_root / arm_spec.eval_rel
    exp_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    manifest_trials = []
    resolved_ids: list[str] = []
    unresolved_ids: list[str] = []
    empty_patch_ids: list[str] = []

    for idx, (iid, resolved, plan_tok, exec_in, exec_out, ave_count) in enumerate(instances, start=1):
        tdir = exp_dir / "trials" / iid / "trial_1"
        exec_dir = tdir / "agent-state" / iid / "telemetry" / "executions" / f"exec_{idx}"
        exec_dir.mkdir(parents=True, exist_ok=True)

        task_id = f"task_{arm_spec.arm_id}_{idx}"
        patch_content = f"diff --git a/{iid}.py b/{iid}.py\n+fix\n" if (resolved or idx % 2 == 1) else ""
        (tdir / "model.patch").write_text(patch_content, encoding="utf-8")

        run_json = {
            "agent_configuration": {
                "context_mode": arm_spec.context_mode,
                "llm_model": "gemini-3.5-flash-lite",
                "provider": "gemini",
            },
            "agent_task_id": task_id,
            "base_commit": "abc123",
            "budget_enforcement": "post_call_soft_cap",
            "dataset": "SWE-bench/SWE-bench_Verified",
            "dataset_revision": "78f471bf655a3137b2e8a75af1501690ec009ec3",
            "error": None,
            "git_commit": git_commit,
            "git_dirty": False,
            "instance_id": iid,
            "internal_verification": {"status": "rejected", "verified": False},
            "run_status": "incomplete",
        }
        (tdir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")

        total_tok = plan_tok + exec_in + exec_out
        summary_json = {
            "task_id": task_id,
            "status": "blocked",
            "duration_ms": 12000.0 + idx * 500.0,
            "activity": {"rounds": 1, "replan_count": 0, "recovery_attempts": 0},
            "outcome": {"classification": "blocked", "verified": False},
            "resource_usage": {
                "llm_calls": 2,
                "tool_actions": 1,
                "provider_reported_input_tokens": plan_tok - 100 + exec_in,
                "provider_reported_output_tokens": 100 + exec_out,
                "provider_reported_total_tokens": total_tok,
                "estimated_tokens": None,
                "token_provenance": "provider_reported",
            },
            "telemetry": {"complete": True, "sequence_gaps": 0, "malformed_lines": 0},
        }
        (exec_dir / "summary.json").write_text(json.dumps(summary_json), encoding="utf-8")
        (exec_dir / "manifest.json").write_text(json.dumps({"telemetry_incomplete": False}), encoding="utf-8")

        events = [
            {
                "event_id": f"ev_plan_{idx}",
                "event_type": "llm_invocation_completed",
                "round_number": 1,
                "payload": {
                    "role": "planner",
                    "stage": "planning",
                    "adaptive_tier": 0 if arm_spec.context_mode == "adaptive" else None,
                    "local_duration_ms": 500.0,
                    "success": True,
                    "usage": {"input_tokens": plan_tok - 100, "output_tokens": 100, "total_tokens": plan_tok},
                },
            },
            {
                "event_id": f"ev_exec_{idx}",
                "event_type": "llm_invocation_completed",
                "round_number": 1,
                "payload": {
                    "role": "executor",
                    "stage": "execution",
                    "input_tokens": exec_in,
                    "output_tokens": exec_out,
                    "total_tokens": exec_in + exec_out,
                    "success": True,
                },
            },
            {
                "event_id": f"ev_verif_{idx}",
                "event_type": "verification_completed",
                "round_number": 1,
                "payload": {"host_test_status": "env_unavailable", "static_check_passed": True, "status": "rejected"},
            },
        ]
        for a_idx in range(ave_count):
            events.append(
                {
                    "event_id": f"ev_ave_{idx}_{a_idx}",
                    "event_type": "action_validation_failed",
                    "round_number": 1,
                    "payload": {"error": "no-op edit: new_text is identical to old_text"},
                }
            )
        # Add a duplicate event_id to verify deduplication
        if ave_count > 0:
            events.append(dict(events[-1]))

        (exec_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
        )

        manifest_trials.append(
            {
                "instance_id": iid,
                "trial_index": 1,
                "output_dir": f"trials/{iid}/trial_1",
                "run_json": f"trials/{iid}/trial_1/run.json",
                "model_patch": f"trials/{iid}/trial_1/model.patch",
                "run_status": "incomplete",
            }
        )
        if resolved:
            resolved_ids.append(iid)
        elif not patch_content:
            empty_patch_ids.append(iid)
        else:
            unresolved_ids.append(iid)

        rep_dir = eval_dir / "logs" / "run_evaluation" / eval_dir.name / "gemini__gemini-3.5-flash-lite" / iid
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "report.json").write_text(
            json.dumps(
                {
                    iid: {
                        "resolved": resolved,
                        "patch_successfully_applied": bool(patch_content),
                        "tests_status": {
                            "FAIL_TO_PASS": {"success": ["t1"] if resolved else [], "failure": [] if resolved else ["t1"]},
                            "PASS_TO_PASS": {"success": ["p1"], "failure": []},
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

    exp_manifest = {
        "context_mode": arm_spec.context_mode,
        "dataset_revision": "78f471bf655a3137b2e8a75af1501690ec009ec3",
        "git_commit": git_commit,
        "git_dirty": False,
        "budget_enforcement": "post_call_soft_cap",
        "experiment_spec": {
            "experiment_id": "synthetic-cohort",
            "treatment": arm_spec.arm_id,
            "context_mode": arm_spec.context_mode,
            "dataset": "SWE-bench/SWE-bench_Verified",
            "dataset_revision": "78f471bf655a3137b2e8a75af1501690ec009ec3",
            "llm_model": "gemini-3.5-flash-lite",
            "provider": "gemini",
            "instance_ids": [row[0] for row in instances],
            "max_token_estimate": 60000,
            "max_rounds": 6,
            "max_replans": 2,
        },
        "trials": manifest_trials,
    }
    (exp_dir / "experiment_manifest.json").write_text(json.dumps(exp_manifest), encoding="utf-8")

    (eval_dir / f"gemini.{eval_dir.name}.json").write_text(
        json.dumps(
            {
                "resolved_ids": resolved_ids,
                "unresolved_ids": unresolved_ids,
                "empty_patch_ids": empty_patch_ids,
                "error_ids": [],
            }
        ),
        encoding="utf-8",
    )


def test_formatting_and_latex_escaping():
    mod = _load_exporter_module()
    assert mod.latex_escape("02_compact_ll 50% & #1") == r"02\_compact\_ll 50\% \& \#1"
    assert mod.fmt_int(12345) == "12,345"
    assert mod.fmt_int(None) == "n/a"
    assert mod.fmt_float(15543.75, 1) == "15,543.8"
    assert mod.fmt_signed_pct(-27.8) == "-27.8%"
    assert mod.fmt_signed_pct(16.9) == "+16.9%"
    assert mod.fmt_k(12400) == "12.4k"
    assert mod.fmt_ci([-13.7, 42.5]) == "[-13.7%, +42.5%]"


def test_scan_trial_telemetry_dedup_and_env_violation(tmp_path: Path):
    mod = _load_exporter_module()
    iid = "repo__issue-1"
    tdir = tmp_path / "trial_1"
    exec_dir = tdir / "agent-state" / iid / "telemetry" / "executions" / "exec_1"
    exec_dir.mkdir(parents=True)
    (tdir / "model.patch").write_text("", encoding="utf-8")
    (tdir / "run.json").write_text(json.dumps({"error": None}), encoding="utf-8")

    ev_ave = {"event_id": "e1", "event_type": "action_validation_failed", "payload": {"error": "no-op"}}
    ev_503 = {"event_id": "e2", "event_type": "llm_invocation_completed", "payload": {"error": "HTTP 503 Service Unavailable"}}
    ev_env = {"event_id": "e3", "event_type": "verification_completed", "payload": {"host_test_status": "env_unavailable"}}
    (exec_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in (ev_ave, ev_ave, ev_503, ev_env)) + "\n",
        encoding="utf-8",
    )

    clean = mod._scan_trial_telemetry(tdir, iid, False)
    assert clean["patch_bytes"] == 0
    assert clean["distinct_ave_count"] == 1
    assert clean["distinct_503_count"] == 1
    assert clean["distinct_429_count"] == 0
    assert clean["has_env_unavailable"] is True
    assert clean["internal_verified_violation"] is False

    viol = mod._scan_trial_telemetry(tdir, iid, True)
    assert viol["internal_verified_violation"] is True


def test_end_to_end_export_on_synthetic_fixtures_is_deterministic(tmp_path: Path):
    mod = _load_exporter_module()
    paper_root = tmp_path / "paper_swebench"
    b4_root = tmp_path / "b4_swebench"

    # Build synthetic instances for all 7 canonical arms and 5 B4 contrast arms
    for idx, spec in enumerate(mod.CANONICAL_PAPER_ARMS):
        instances = [
            ("repo__task-1", True, 2000 + idx * 100, 8000, 1000 + idx * 400, idx % 2),
            ("repo__task-2", idx % 2 == 1, 2200 + idx * 100, 9000, 1200 + idx * 500, 0),
        ]
        _write_synthetic_arm(paper_root, spec, instances, git_commit="c06ebd2000000")

    for idx, spec in enumerate(mod.FROZEN_B4_ARMS):
        instances = [
            ("repo__task-1", True, 1800, 6000, 1500 + idx * 8000, idx),
            ("repo__task-2", False, 1900, 6500, 2000 + idx * 9000, 0),
        ]
        _write_synthetic_arm(b4_root, spec, instances, git_commit="d675edf000000")

    out1 = tmp_path / "exports_1"
    out2 = tmp_path / "exports_2"
    m1 = mod.export_paper_artifacts(out1, paper_swebench_root=paper_root, b4_swebench_root=b4_root)
    m2 = mod.export_paper_artifacts(out2, paper_swebench_root=paper_root, b4_swebench_root=b4_root)

    assert m1 == m2
    assert len(m1["canonical_paper_arms"]) == 7
    assert len(m1["frozen_b4_contrast_arms"]) == 5
    assert len(m1["paired_comparisons"]) == 10
    assert m1["hygiene_summary"]["canonical_total_warnings"] == 0
    assert m1["hygiene_summary"]["canonical_internal_verified_violations"] == 0

    # Verify byte-for-byte determinism across all exported files
    expected_files = [
        "frozen_manifest.json",
        "tables.md",
        "tables.tex",
        "README.md",
        "figures/fig1_pareto_tokens_vs_resolve.svg",
        "figures/fig2_stage_role_token_breakdown.svg",
        "figures/fig3_paired_token_reduction_ci.svg",
        "figures/fig4_unpinned_vs_pinned_exec_output.svg",
    ]
    for rel in expected_files:
        p1, p2 = out1 / rel, out2 / rel
        assert p1.is_file() and p2.is_file()
        assert p1.read_bytes() == p2.read_bytes(), f"Non-deterministic output for {rel}"

    # Validate SVG XML structure and bounding-box layout (zero overlaps/clipping)
    for rel in expected_files:
        if rel.endswith(".svg"):
            svg_text = (out1 / rel).read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            assert root.tag.endswith("svg")
            assert mod.audit_svg_layout(svg_text) == [], f"Layout issues in {rel}"

    # Validate all 5 LaTeX labels
    tex = (out1 / "tables.tex").read_text(encoding="utf-8")
    for label in (
        "tab:main_results",
        "tab:stage_attribution",
        "tab:paired_comparisons",
        "tab:schema_x_thinking",
        "tab:per_task_matrix",
    ):
        assert f"\\label{{{label}}}" in tex


def test_svg_layout_audit_zero_collisions_on_canonical_like_ties():
    """Verify zero text overlaps, point overlaps, or clipping on tied-rate canonical values."""
    mod = _load_exporter_module()
    arms = [
        {"arm_id": "01_baseline_ll", "short_label": "01 Base (L/L)", "context_mode": "baseline",
         "n_total": 12, "official_resolved": 7, "resolution_rate": 7 / 12,
         "mean_provider_tokens": 21521.9, "total_tokens": 258263,
         "stages": {"planning": {"total_tokens": 30000}, "replanning": {"total_tokens": 5000},
                    "execution": {"input_tokens": 200000, "output_tokens": 23263}}},
        {"arm_id": "02_compact_ll", "short_label": "02 Comp (L/L)", "context_mode": "compact",
         "n_total": 12, "official_resolved": 9, "resolution_rate": 9 / 12,
         "mean_provider_tokens": 15543.8, "total_tokens": 186526,
         "stages": {"planning": {"total_tokens": 25000}, "replanning": {"total_tokens": 4000},
                    "execution": {"input_tokens": 145617, "output_tokens": 11909}}},
        {"arm_id": "03_adaptive_ll_r3", "short_label": "03 Adap (L/L)", "context_mode": "adaptive",
         "n_total": 12, "official_resolved": 8, "resolution_rate": 8 / 12,
         "mean_provider_tokens": 12634.2, "total_tokens": 151610,
         "stages": {"planning": {"total_tokens": 22000}, "replanning": {"total_tokens": 3000},
                    "execution": {"input_tokens": 116610, "output_tokens": 10000}}},
        {"arm_id": "04_compact_hl", "short_label": "04 Comp (H/L)", "context_mode": "compact",
         "n_total": 12, "official_resolved": 9, "resolution_rate": 9 / 12,
         "mean_provider_tokens": 19877.6, "total_tokens": 238531,
         "stages": {"planning": {"total_tokens": 35000}, "replanning": {"total_tokens": 4000},
                    "execution": {"input_tokens": 189131, "output_tokens": 10400}}},
        {"arm_id": "05_compact_lh_r3", "short_label": "05 Comp (L/H)", "context_mode": "compact",
         "n_total": 12, "official_resolved": 9, "resolution_rate": 9 / 12,
         "mean_provider_tokens": 18586.4, "total_tokens": 223037,
         "stages": {"planning": {"total_tokens": 26000}, "replanning": {"total_tokens": 3500},
                    "execution": {"input_tokens": 156337, "output_tokens": 37200}}},
        {"arm_id": "06_compact_hh", "short_label": "06 Comp (H/H)", "context_mode": "compact",
         "n_total": 12, "official_resolved": 7, "resolution_rate": 7 / 12,
         "mean_provider_tokens": 23346.1, "total_tokens": 280153,
         "stages": {"planning": {"total_tokens": 42000}, "replanning": {"total_tokens": 6000},
                    "execution": {"input_tokens": 189853, "output_tokens": 42300}}},
        {"arm_id": "07_adaptive_lh", "short_label": "07 Adap (L/H)", "context_mode": "adaptive",
         "n_total": 12, "official_resolved": 7, "resolution_rate": 7 / 12,
         "mean_provider_tokens": 19086.4, "total_tokens": 229037,
         "stages": {"planning": {"total_tokens": 28000}, "replanning": {"total_tokens": 4000},
                    "execution": {"input_tokens": 162037, "output_tokens": 35000}}},
    ]
    b4_arms = [
        {"arm_id": "m7e_compact_ll", "stages": {"execution": {"output_tokens": 3505}}},
        {"arm_id": "b4_compact_hl", "stages": {"execution": {"output_tokens": 6210}}},
        {"arm_id": "b4_compact_lh", "stages": {"execution": {"output_tokens": 92100}}},
        {"arm_id": "b4_compact_hh", "stages": {"execution": {"output_tokens": 205000}}},
    ]
    paired = [
        {"label": "02 vs 01", "group": "compaction", "resolve_delta_count": 2,
         "mean_token_reduction_percent": 16.9, "token_reduction_percent_95_ci": [-13.7, 42.5]},
        {"label": "03 vs 01", "group": "compaction", "resolve_delta_count": 1,
         "mean_token_reduction_percent": 31.4, "token_reduction_percent_95_ci": [12.5, 49.8]},
        {"label": "05 vs 02", "group": "thinking", "resolve_delta_count": 0,
         "mean_token_reduction_percent": -18.1, "token_reduction_percent_95_ci": [-36.2, -3.1]},
        {"label": "06 vs 02", "group": "thinking", "resolve_delta_count": -2,
         "mean_token_reduction_percent": -60.9, "token_reduction_percent_95_ci": [-112.9, -20.2]},
    ]
    manifest = {
        "canonical_paper_arms": arms,
        "frozen_b4_contrast_arms": b4_arms,
        "paired_comparisons": paired,
    }
    for name, svg in (
        ("fig1", mod.render_fig1_pareto_svg(manifest)),
        ("fig2", mod.render_fig2_stage_breakdown_svg(manifest)),
        ("fig3", mod.render_fig3_paired_ci_svg(manifest)),
        ("fig4", mod.render_fig4_exec_output_svg(manifest)),
    ):
        assert mod.audit_svg_layout(svg) == [], f"{name} reported layout issues"
