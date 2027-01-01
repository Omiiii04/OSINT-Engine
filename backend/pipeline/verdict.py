"""
backend/pipeline/verdict.py
-----------------------------
Improved verdict engine: rule-based + probabilistic.

FIX LOG:
  - BUG: `"verdict_reason": reason if "reason" in dir() else "unknown"`
    `dir()` returns module/object attributes, NOT local variable names.
    It always fell through to "unknown".  Fixed to use a pre-initialised
    local variable and `locals()` as a guard.
  - Added `independent_domains` and `temporal_penalty` to the trace dict
    so tests and the frontend trace-tab can read them.
  - compute_verdict now accepts the enriched AggregationResult and
    forwards diversity/temporal data into the trace.
"""
import logging
import math
from typing import List, Tuple

from pipeline.aggregator import AggregationResult
from config import settings

logger = logging.getLogger(__name__)


def compute_confidence(agg: AggregationResult) -> float:
    """Return a bounded evidence-strength score, not a calibrated probability.

    Credibility and stance agreement are the primary signals. Independent
    domain diversity and evidence quantity contribute smaller capped terms.
    Calibration requires a labelled, held-out dataset and is intentionally
    not claimed by this deterministic heuristic.
    """
    evidence_quantity = min(1.0, max(0, agg.evidence_count) / 10.0)
    domain_diversity = min(1.0, max(0, agg.independent_domains) / 4.0)
    score = (
        0.40 * max(0.0, min(1.0, agg.avg_credibility))
        + 0.35 * max(0.0, min(1.0, agg.agreement))
        + 0.15 * domain_diversity
        + 0.10 * evidence_quantity
    )
    return round(max(0.0, min(0.95, score)), 3)


def compute_verdict(
    agg: AggregationResult,
    evidence: list,
) -> Tuple[str, float, list, dict]:
    """
    Map aggregation result → (verdict, confidence, top_sources, trace).
    """
    n = agg.evidence_count
    ratio = agg.support_ratio
    agreement = agg.agreement
    tier1 = agg.tier1_count
    avg_cred = agg.avg_credibility

    if agg.early_exit:
        true_threshold = settings.early_exit_ratio_high
        false_threshold = settings.early_exit_ratio_low
    else:
        base_true = min(0.82, 0.62 + (n / 50))
        cred_adjust = (avg_cred - 0.5) * 0.15
        true_threshold = min(0.90, base_true + cred_adjust)
        false_threshold = max(0.10, 1.0 - true_threshold)

    # ── Guard: insufficient evidence ──────────────────────────────────────────
    if n < 2 or avg_cred < 0.35:
        verdict = "UNVERIFIED"
        reason = "insufficient_credible_evidence"

    # ── Guard: no opinionated evidence ────────────────────────────────────────
    elif agg.support_weight + agg.contradiction_weight == 0:
        verdict = "UNVERIFIED"
        reason = "all_neutral_evidence"

    elif agg.opinionated_domains < 2:
        verdict = "UNVERIFIED"
        reason = "insufficient_independent_sources"

    elif agg.event_date and agg.temporal_penalty > 0.25:
        verdict = "MISLEADING" if agg.support_weight and agg.contradiction_weight else "UNVERIFIED"
        reason = "temporal_mismatch"

    # ── Early exit (pre-computed by aggregator) ───────────────────────────────
    elif agg.early_exit:
        verdict = agg.verdict_hint       # TRUE or FALSE
        reason = f"early_exit:{agg.early_exit_reason}"

    # ── Conflicting: near-equal weights ──────────────────────────────────────
    elif agreement < 0.15 and agg.support_weight > 0 and agg.contradiction_weight > 0:
        verdict = "CONFLICTING"
        reason = "near_equal_weight_disagreement"

    # ── Dynamic thresholds ────────────────────────────────────────────────────
    else:
        if ratio >= true_threshold:
            verdict = "TRUE"
            reason = f"ratio={ratio:.3f}>={true_threshold:.3f}"
        elif ratio <= false_threshold:
            verdict = "FALSE"
            reason = f"ratio={ratio:.3f}<={false_threshold:.3f}"
        elif 0.28 <= ratio <= 0.72:
            verdict = "MISLEADING"
            reason = f"mixed_evidence ratio={ratio:.3f}"
        else:
            verdict = "MISLEADING"
            reason = f"borderline ratio={ratio:.3f}"

    # ── Evidence-quality gate before returning TRUE or FALSE ──────────────────
    gate_failures: List[str] = []
    if verdict in ("TRUE", "FALSE"):
        if agg.opinionated_tier1_domains < settings.quality_gate_min_tier1:
            gate_failures.append("no_tier1_source")
        if agg.independent_clusters < settings.quality_gate_min_clusters:
            gate_failures.append("syndicated_only")
        if agg.substantive_opinionated_count < 1:
            gate_failures.append("snippet_only")
    if gate_failures:
        verdict = "UNVERIFIED"
        reason = f"quality_gate:{','.join(gate_failures)}"

    raw_confidence = compute_confidence(agg)
    confidence = raw_confidence

    # Discount for uncertain verdicts
    if verdict in ("CONFLICTING", "UNVERIFIED"):
        confidence = round(confidence * 0.7, 3)
        if gate_failures:
            confidence = min(confidence, 0.55)
    elif verdict == "MISLEADING":
        confidence = round(confidence * 0.85, 3)

    confidence = max(0.05, min(0.95, confidence))

    # ── Top sources ────────────────────────────────────────────────────────────
    top_sources = sorted(
        evidence,
        key=lambda e: (getattr(e, "credibility", 0) * 0.6 + getattr(e, "score", 0) * 0.4),
        reverse=True,
    )[:5]

    sources_out = [
        {
            "title": getattr(e, "title", "")[:100],
            "url": getattr(e, "url", ""),
            "domain": e.domain,
            "snippet": e.snippet[:300],
            "published_at": e.published_at,
            "source": getattr(e, "source", ""),
            "credibility_score": round(getattr(e, "credibility", 0.4), 3),
            "credibility": _cred_label(getattr(e, "credibility", 0.4)),
            "stance": getattr(e, "stance", "NEUTRAL"),
            "stance_confidence": round(getattr(e, "stance_confidence", 0), 3),
            "semantic_similarity": round(getattr(e, "semantic_similarity", 0), 3),
        }
        for e in top_sources
    ]

    trace = {
        "verdict_reason": reason,           # FIX: was always "unknown" before
        "support_ratio": ratio,
        "contradiction_ratio": agg.contradiction_ratio,
        "evidence_count": n,
        "tier1_count": tier1,
        "supporting_count": agg.supporting_count,
        "contradicting_count": agg.contradicting_count,
        "neutral_count": agg.neutral_count,
        "supporting_weight": agg.support_weight,
        "contradicting_weight": agg.contradiction_weight,
        "avg_credibility": avg_cred,
        "agreement": agreement,
        "early_exit": agg.early_exit,
        "early_exit_reason": agg.early_exit_reason,
        "confidence_raw": raw_confidence,
        "confidence_final": confidence,
        "confidence_semantics": "heuristic_evidence_strength_not_calibrated_probability",
        # FIX: these were referenced in tests but never populated
        "independent_domains": agg.independent_domains,
        "opinionated_domains": agg.opinionated_domains,
        "independent_clusters": agg.independent_clusters,
        "opinionated_tier1_domains": agg.opinionated_tier1_domains,
        "substantive_opinionated_count": agg.substantive_opinionated_count,
        "quality_gate_passed": not gate_failures,
        "quality_gate_failures": gate_failures,
        "event_date": agg.event_date,
        "temporal_penalty": agg.temporal_penalty,
        "adversarial_risk": agg.adversarial_risk,
        "quality_score": agg.quality_score,
        # Legacy frontend keys
        "threshold_TRUE": round(true_threshold, 4),
        "threshold_FALSE": round(false_threshold, 4),
        "temporal_mismatch": agg.temporal_penalty > 0.25,
        "echo_chamber_penalty": agg.independent_domains < 2 and n >= 3,
    }

    logger.info(
        f"[Verdict] {verdict} | conf={confidence} | "
        f"ratio={ratio:.3f} | n={n} | tier1={tier1} | "
        f"domains={agg.independent_domains} | "
        f"clusters={agg.independent_clusters} | "
        f"tier1_dom={agg.opinionated_tier1_domains} | "
        f"substantive={agg.substantive_opinionated_count}"
    )

    return verdict, confidence, sources_out, trace


def _cred_label(score: float) -> str:
    if score >= 0.85:
        return "HIGH"
    if score >= 0.55:
        return "MEDIUM"
    return "LOW"
