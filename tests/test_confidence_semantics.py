from pipeline.aggregator import AggregationResult
from pipeline.verdict import compute_confidence


def test_confidence_is_bounded_and_rewards_independent_evidence():
    weak = AggregationResult(
        evidence_count=2,
        avg_credibility=0.4,
        agreement=0.2,
        independent_domains=1,
    )
    strong = AggregationResult(
        evidence_count=8,
        avg_credibility=0.9,
        agreement=0.95,
        independent_domains=4,
    )

    weak_score = compute_confidence(weak)
    strong_score = compute_confidence(strong)

    assert 0.0 <= weak_score <= 0.95
    assert 0.0 <= strong_score <= 0.95
    assert strong_score > weak_score


def test_confidence_does_not_claim_calibration():
    # This score is a bounded evidence-strength heuristic, not a probability.
    result = AggregationResult(
        evidence_count=4,
        avg_credibility=0.8,
        agreement=0.8,
        independent_domains=3,
    )
    assert compute_confidence(result) < 0.95
