"""Deterministic context sizing for adaptive runs."""

from __future__ import annotations


def resolve_adaptive_context_tier(
    tokens_used: int, max_token_estimate: int, round_index: int,
    replan_count: int, last_verification_failed: bool,
) -> tuple[int, str]:
    """Return (tier, reason), escalating monotonically by the strongest trigger."""
    ratio = tokens_used / max_token_estimate if max_token_estimate > 0 else 1.0
    if ratio >= 0.75 or replan_count >= 2:
        reasons = []
        if ratio >= 0.75: reasons.append("token_budget_75_percent")
        if replan_count >= 2: reasons.append("multiple_replans")
        return 2, "+".join(reasons)
    if ratio >= 0.50 or replan_count >= 1 or round_index >= 3 or last_verification_failed:
        reasons = []
        if ratio >= 0.50: reasons.append("token_budget_50_percent")
        if replan_count >= 1: reasons.append("replanned")
        if round_index >= 3: reasons.append("round_3_or_later")
        if last_verification_failed: reasons.append("verification_failed")
        return 1, "+".join(reasons)
    return 0, "initial_context"
