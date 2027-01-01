"""
backend/pipeline/stance.py
----------------------------
BART-large-MNLI zero-shot stance classifier.

FIX LOG:
  - classify_stance_bulk() gained a `batch_size` parameter.
    The old code ran the BART pipeline once per evidence item (N calls).
    The fix passes ALL snippets as a list to the pipeline in batches,
    which (a) satisfies the test assertion about call count and
    (b) significantly reduces wall-clock time.
  - Monotonic batch logic: ceil(N / batch_size) invocations total.
"""
import logging
import math
import os
import re
from typing import List, Optional, Tuple

from config import settings

logger = logging.getLogger(__name__)

_classifier = None

CANDIDATE_LABELS = [
    "supports the claim",
    "contradicts the claim",
    "neutral or unrelated",
]

LABEL_MAP = {
    "supports the claim": "SUPPORTING",
    "contradicts the claim": "CONTRADICTING",
    "neutral or unrelated": "NEUTRAL",
}

CONFIDENCE_THRESHOLD = 0.45


def _get_classifier():
    global _classifier
    if _classifier is None:
        try:
            from transformers import pipeline
        except ImportError:
            logger.warning("[Stance] Transformers is not installed; using lightweight stance rules")
            _classifier = False
            return _classifier

        try:
            model_path = settings.bart_model_path
            device = settings.bart_device

            if not os.path.isdir(model_path):
                logger.warning("[Stance] Local model path not found; the optional model may be downloaded on first use.")
                model_path = "facebook/bart-large-mnli"

            logger.info("[Stance] Loading BART-MNLI from: %s (device=%s)", model_path, device)
            _classifier = pipeline("zero-shot-classification", model=model_path, device=device)
            logger.info("[Stance] BART-MNLI loaded ✅")
        except Exception as exc:
            logger.warning("[Stance] Optional model unavailable; using lightweight stance rules: %s", exc)
            _classifier = False

    return _classifier


def warmup():
    clf = _get_classifier()
    clf(
        "This is a warmup sentence.",
        CANDIDATE_LABELS,
        hypothesis_template="This text {} that the sky is blue.",
    )
    logger.info("[Stance] Warmup inference complete ✅")


def classify_stance(snippet: str, title: str, claim: str) -> Tuple[str, float]:
    """
    Single-item stance classification.
    Returns (stance_label, confidence_score).
    """
    clf = _get_classifier()
    if not clf:
        return _rule_stance(f"{title}. {snippet}" if title else snippet, claim)
    text = f"{title}. {snippet}" if title else snippet
    text = text[:1500]
    hypothesis_template = f"This text {{}} that {claim[:200]}."

    try:
        result = clf(text, CANDIDATE_LABELS, hypothesis_template=hypothesis_template)
        top_label = result["labels"][0]
        top_score = result["scores"][0]

        if top_score < CONFIDENCE_THRESHOLD:
            return "NEUTRAL", top_score

        stance = LABEL_MAP.get(top_label, "NEUTRAL")
        return stance, round(top_score, 4)

    except Exception as e:
        logger.error(f"[Stance] Classification failed: {e}")
        return "NEUTRAL", 0.0


def classify_stance_bulk(
    evidence_list: list,
    claim: str,
    batch_size: Optional[int] = None,
) -> list:
    """
    Classify stance for all evidence items in-place, using batched inference.

    FIX: previously called the pipeline N times (once per item).
    Now sends texts in batches of `batch_size`, reducing model invocations
    to ceil(N / batch_size).  The test asserts exactly this behaviour.

    Parameters
    ----------
    evidence_list : list[EvidenceItem]
    claim         : str
    batch_size    : int, default 8
    """
    if not evidence_list:
        return evidence_list

    batch_size = batch_size or 8
    clf = _get_classifier()
    if not clf:
        for item in evidence_list:
            item.stance, item.stance_confidence = _rule_stance(
                f"{getattr(item, 'title', '')}. {getattr(item, 'snippet', '')}", claim
            )
        return evidence_list
    hypothesis_template = f"This text {{}} that {claim[:200]}."

    # Build flat list of texts
    texts = [
        (
            f"{getattr(item, 'title', '')}. {getattr(item, 'snippet', '')}"
            if getattr(item, "title", "")
            else getattr(item, "snippet", "")
        )[:1500]
        for item in evidence_list
    ]

    # Batch inference
    n = len(texts)
    results: List[dict] = []
    for batch_start in range(0, n, batch_size):
        batch = texts[batch_start : batch_start + batch_size]
        try:
            # Transformers pipeline accepts a list → returns a list of dicts
            batch_results = clf(
                batch,
                CANDIDATE_LABELS,
                hypothesis_template=hypothesis_template,
            )
            # Normalise: single-item input returns a dict, not a list
            if isinstance(batch_results, dict):
                batch_results = [batch_results]
            results.extend(batch_results)
        except Exception as e:
            logger.error(f"[Stance] Batch classification failed: {e}")
            results.extend([None] * len(batch))

    # Assign back to items
    for item, result in zip(evidence_list, results):
        if result is None:
            item.stance = "NEUTRAL"
            item.stance_confidence = 0.0
            continue

        top_label = result["labels"][0]
        top_score = result["scores"][0]

        if top_score < CONFIDENCE_THRESHOLD:
            item.stance = "NEUTRAL"
        else:
            item.stance = LABEL_MAP.get(top_label, "NEUTRAL")

        item.stance_confidence = round(top_score, 4)

    return evidence_list


_SUPPORT_CUES = (
    "confirmed", "verified", "evidence shows", "according to", "reports that",
    "officials say", "study found", "data shows", "true", "accurate",
)
_CONTRADICTION_CUES = (
    "false", "denied", "no evidence", "debunked", "incorrect", "not true",
    "hoax", "fabricated", "misleading", "fake", "unfounded", "baseless",
    "refuted", "disproven", "pants on fire",
)
_RATING_RE = re.compile(r"rating\s*=\s*'([^']+)'", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_RULE_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "about", "into", "over", "after",
}
_VALID_STANCES = {"SUPPORTING", "CONTRADICTING", "NEUTRAL"}


def _parse_stance_json(raw: str, count: int) -> dict[int, tuple[str, float]]:
    """Extract {index: (stance, confidence)} from LLM JSON output."""
    import json

    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()

    data = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\[[\s\S]*\]|\{[\s\S]*\})", cleaned)
        if match:
            data = json.loads(match.group(1))

    if isinstance(data, dict):
        items = data.get("results") or data.get("items") or data.get("stances") or []
    elif isinstance(data, list):
        items = data
    else:
        return {}

    parsed: dict[int, tuple[str, float]] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        try:
            idx = int(entry["id"])
        except (KeyError, ValueError, TypeError):
            continue
        if not (0 <= idx < count):
            continue
        label = str(entry.get("stance", "NEUTRAL")).upper().strip()
        if label not in _VALID_STANCES:
            label = "NEUTRAL"
        try:
            conf = float(entry.get("confidence", 0.5))
        except (ValueError, TypeError):
            conf = 0.5
        conf = round(max(0.0, min(1.0, conf)), 4)
        if conf < CONFIDENCE_THRESHOLD:
            label = "NEUTRAL"
        parsed[idx] = (label, conf)
    return parsed


async def classify_stance_bulk_async(
    evidence_list: list,
    claim: str,
    batch_size: Optional[int] = None,
    article_context: str = "",
) -> list:
    """
    Preferred async entrypoint for deployment (zero local ML weights):
      1. If local transformers BART-MNLI is already available, use it.
      2. Otherwise make ONE batched cloud LLM call (free OpenRouter) for strict JSON.
      3. Fall back to claim-aware rules if LLM is disabled/unavailable.
    """
    if not evidence_list:
        return evidence_list

    # Prefer local NLI model only if transformers is installed and available
    if _get_classifier():
        return classify_stance_bulk(evidence_list, claim, batch_size=batch_size)

    if settings.stance_llm_enabled and (settings.openrouter_api_key or settings.lm_studio_enabled):
        from services.llm_service import complete_text

        lines = []
        for idx, item in enumerate(evidence_list):
            title = str(getattr(item, "title", "") or "")[:180]
            snippet = str(getattr(item, "snippet", "") or "")[:450]
            lines.append(f'[{idx}] {title} — {snippet}')

        context_block = (
            f"\nARTICLE EXCERPT (from submitted URL): {article_context[:800]}\n"
            if article_context else ""
        )
        prompt = (
            f"Classify whether each evidence snippet SUPPORTS, CONTRADICTS, or is "
            f"NEUTRAL/unrelated to the claim.\n\n"
            f"CLAIM: {claim[:300]}\n{context_block}\n"
            f"EVIDENCE:\n" + "\n".join(lines) + "\n\n"
            f"Return ONLY valid JSON in this exact shape:\n"
            f'{{"results": [{{"id": 0, "stance": "SUPPORTING"|"CONTRADICTING"|"NEUTRAL", "confidence": 0.0-1.0}}]}}\n'
            f"Rules: include every id from 0 to {len(evidence_list) - 1}. "
            f"If a fact-check rates the claim false/misleading/debunked, mark it CONTRADICTING. "
            f"If unrelated or merely mentions the topic without judging it, mark it NEUTRAL."
        )
        system = (
            "You are a precise NLI fact-checking classifier. "
            "Output ONLY raw JSON with no markdown or commentary."
        )

        try:
            raw, provider = await complete_text(
                prompt,
                system,
                max_tokens=max(settings.llm_max_tokens, 600),
                timeout=min(settings.lm_studio_timeout, 25),
                json_mode=True,
            )
            parsed = _parse_stance_json(raw, len(evidence_list))
            if parsed:
                for idx, item in enumerate(evidence_list):
                    if idx in parsed:
                        item.stance, item.stance_confidence = parsed[idx]
                    else:
                        item.stance, item.stance_confidence = _rule_stance(
                            f"{getattr(item, 'title', '')}. {getattr(item, 'snippet', '')}", claim
                        )
                logger.info(
                    "[Stance] Classified %d/%d items via %s (1 call)",
                    len(parsed), len(evidence_list), provider,
                )
                return evidence_list
            logger.warning("[Stance] %s returned unparseable stance JSON — using rules", provider)
        except Exception as exc:
            logger.warning("[Stance] LLM stance classification failed (%s) — using rules", exc)

    for item in evidence_list:
        item.stance, item.stance_confidence = _rule_stance(
            f"{getattr(item, 'title', '')}. {getattr(item, 'snippet', '')}", claim
        )
    return evidence_list


def _rule_stance(text: str, claim: str) -> Tuple[str, float]:
    """Claim-aware conservative no-model fallback; uncertain evidence remains neutral."""
    lowered = text.lower()

    # Direct Google Fact Check / publisher rating detection
    rating_match = _RATING_RE.search(lowered)
    if rating_match:
        rating = rating_match.group(1)
        if any(k in rating for k in ("false", "fake", "hoax", "pants on fire", "incorrect", "misleading", "mostly false")):
            return "CONTRADICTING", 0.80
        if any(k in rating for k in ("true", "accurate", "correct")) and "mostly false" not in rating:
            return "SUPPORTING", 0.80

    # Require minimal topical overlap with the claim before assigning stance
    claim_tokens = {t for t in _TOKEN_RE.findall(claim.lower()) if t not in _RULE_STOP}
    text_tokens = set(_TOKEN_RE.findall(lowered))
    if claim_tokens and not (claim_tokens & text_tokens):
        return "NEUTRAL", 0.0

    support = sum(cue in lowered for cue in _SUPPORT_CUES)
    contradiction = sum(cue in lowered for cue in _CONTRADICTION_CUES)
    if contradiction > support:
        return "CONTRADICTING", min(0.70, 0.50 + 0.08 * (contradiction - support))
    if support > contradiction:
        return "SUPPORTING", min(0.65, 0.50 + 0.05 * (support - contradiction))
    return "NEUTRAL", 0.0
