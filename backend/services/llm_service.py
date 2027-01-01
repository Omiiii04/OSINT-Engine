"""
backend/services/llm_service.py
---------------------------------
Unified LLM wrapper with:
  - Primary: LM Studio (local, OpenAI-compatible)
  - Fallback: OpenRouter free-model router (OpenAI-compatible)
  - Final fallback: Template strings (always succeeds)
  - Circuit breaker on each provider
"""
import logging
import re
import time
from typing import Optional

from config import settings
from services.circuit_breaker import get_breaker, CircuitBreakerOpenError

logger = logging.getLogger(__name__)

# ── Fallback templates ────────────────────────────────────────────────────────
FALLBACK_TEMPLATES = {
    "TRUE": (
        "Multiple credible sources confirm this claim is accurate. "
        "The evidence from high-credibility outlets consistently supports the statement, "
        "with strong agreement across independent reporting."
    ),
    "FALSE": (
        "Multiple credible sources contradict this claim. "
        "The evidence from fact-checkers and major news outlets consistently "
        "shows this statement is inaccurate or fabricated."
    ),
    "MISLEADING": (
        "The evidence presents a mixed or incomplete picture. "
        "While some aspects may be accurate, the claim lacks important context, "
        "cherry-picks data, or contains distortions that could mislead readers."
    ),
    "CONFLICTING": (
        "High-credibility sources genuinely disagree on this claim. "
        "There is real debate among reliable outlets, and a definitive verdict "
        "cannot be reached with current evidence."
    ),
    "UNVERIFIED": (
        "Insufficient credible evidence was found to verify or refute this claim. "
        "This does not mean the claim is false — it means verifiable sourcing "
        "is currently unavailable."
    ),
}


def _clean_llm_output(raw: str, max_sentences: int = 4) -> str:
    """Strip reasoning tags, intros, and truncate to max_sentences."""
    # Remove <think>...</think> blocks (DeepSeek/Qwen reasoning)
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # Remove common chatty prefixes
    raw = re.sub(
        r"^(Here is|The explanation is|Based on the data|Sure[,!]?).{0,60}[:\n]\s*",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+", raw)
    return " ".join(sentences[:max_sentences]).strip()


# ── LM Studio call ────────────────────────────────────────────────────────────

async def _call_lm_studio(prompt: str, system: str, max_tokens: int = 200) -> str:
    """Call LM Studio local server (OpenAI-compatible)."""
    import httpx  # lazy import so startup is fast if LM Studio is not used

    breaker = get_breaker(
        "lm_studio",
        fail_max=settings.circuit_breaker_fail_max,
        reset_timeout=settings.circuit_breaker_reset_seconds,
    )

    async with breaker:
        # Dynamically discover the loaded model
        target_model = settings.lm_studio_model
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{settings.lm_studio_base_url}/models")
                data = r.json()
                models = [m["id"] for m in data.get("data", [])]
                if models:
                    # Prefer reasoning models for fact-checking
                    models.sort(
                        key=lambda x: 0 if any(k in x.lower() for k in ["deepseek", "r1", "qwen"]) else 1
                    )
                    target_model = models[0]
        except Exception:
            pass  # use default from config

        logger.info(f"[LLM] Calling LM Studio model: {target_model}")

        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }

        async with httpx.AsyncClient(timeout=settings.lm_studio_timeout) as client:
            resp = await client.post(
                f"{settings.lm_studio_base_url}/chat/completions",
                json=payload,
            )
            resp.raise_for_status()
            result = resp.json()
            return _completion_text(result)


def _openrouter_models() -> list[str]:
    """Primary OpenRouter model followed by any configured backup models."""
    models = [settings.openrouter_model.strip()] if settings.openrouter_model.strip() else ["openrouter/free"]
    extras = [
        m.strip()
        for m in (settings.openrouter_fallback_models or "").split(",")
        if m.strip()
    ]
    for m in extras:
        if m not in models:
            models.append(m)
    return models


# ── OpenRouter call ───────────────────────────────────────────────────────────

async def _call_openrouter(
    prompt: str,
    system: str,
    max_tokens: Optional[int] = None,
    timeout: Optional[float] = None,
    json_mode: bool = False,
) -> str:
    """Call OpenRouter using its free-model router (and optional fallbacks)."""
    if not settings.openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY not set")

    breaker = get_breaker(
        "openrouter",
        fail_max=settings.circuit_breaker_fail_max,
        reset_timeout=settings.circuit_breaker_reset_seconds,
    )

    tokens = max(max_tokens or settings.llm_max_tokens, 200)
    req_timeout = timeout or settings.lm_studio_timeout

    async with breaker:
        import httpx

        last_err: Optional[Exception] = None
        for model in _openrouter_models():
            logger.info("[LLM] Calling OpenRouter model: %s (max_tokens=%d)", model, tokens)
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": tokens,
                # Disable internal reasoning tokens so reasoning models return clean final text
                "reasoning": {"effort": "none", "exclude": True},
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}

            try:
                async with httpx.AsyncClient(timeout=req_timeout) as client:
                    headers = {
                        "Authorization": f"Bearer {settings.openrouter_api_key}",
                        "Content-Type": "application/json",
                        "X-Title": "OSINT-Engine",
                    }
                    response = await client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    # Some free models reject response_format or reasoning params with HTTP 400
                    for optional_key in ("response_format", "reasoning"):
                        if response.status_code == 400 and optional_key in payload:
                            payload.pop(optional_key, None)
                            response = await client.post(
                                "https://openrouter.ai/api/v1/chat/completions",
                                headers=headers,
                                json=payload,
                            )
                    response.raise_for_status()
                    result = response.json()
                    return _completion_text(result)
            except Exception as exc:
                last_err = exc
                logger.warning("[LLM] OpenRouter model %s failed: %s", model, exc)

        if last_err is not None:
            raise last_err
        raise ValueError("No OpenRouter models configured")


def _completion_text(result: dict) -> str:
    """Validate provider output before callers clean or persist it."""
    try:
        choice = result["choices"][0]
        message = choice["message"]
        content = message.get("content")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("LLM response did not contain a message") from exc
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        finish = choice.get("finish_reason", "unknown")
        usage = result.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = details.get("reasoning_tokens", 0)
        raise ValueError(
            f"LLM response message was empty (finish_reason={finish}, "
            f"reasoning_tokens={reasoning_tokens})"
        )
    return content.strip()


async def complete_text(
    prompt: str,
    system: str,
    max_tokens: Optional[int] = None,
    timeout: Optional[float] = None,
    json_mode: bool = False,
) -> tuple[str, str]:
    """
    Shared LLM call helper used by explanation and batched stance classification.
    Returns (raw_text, provider_name). Raises if all enabled providers fail.
    """
    tokens = max_tokens or settings.llm_max_tokens
    last_err: Optional[Exception] = None

    if settings.lm_studio_enabled:
        try:
            raw = await _call_lm_studio(prompt, system, max_tokens=tokens)
            return raw, "lm_studio"
        except CircuitBreakerOpenError as exc:
            last_err = exc
            logger.warning("[LLM] LM Studio circuit OPEN — trying OpenRouter")
        except Exception as exc:
            last_err = exc
            logger.warning("[LLM] LM Studio failed: %s — trying OpenRouter", exc)

    try:
        raw = await _call_openrouter(
            prompt, system, max_tokens=tokens, timeout=timeout, json_mode=json_mode
        )
        return raw, "openrouter"
    except CircuitBreakerOpenError as exc:
        last_err = exc
        logger.warning("[LLM] OpenRouter circuit OPEN")
    except Exception as exc:
        last_err = exc
        logger.warning("[LLM] OpenRouter failed: %s", exc)

    raise last_err or RuntimeError("No LLM provider available")


# ── Public API ────────────────────────────────────────────────────────────────

async def generate_explanation(
    claim: str,
    verdict: str,
    top_sources: list,
    algorithm_trace: dict,
    sub_claims: Optional[list] = None,
    article_context: str = "",
) -> tuple[str, str]:
    """
    Generate a 2-4 sentence explanation for the verdict.

    Returns:
        (explanation_text, provider_used)
    """
    source_names = [
        s.get("source", s.get("title", ""))[:30] for s in top_sources[:3]
    ]
    source_str = ", ".join(filter(None, source_names)) or "multiple sources"

    ratio = algorithm_trace.get("support_ratio", 0.5)
    sup_cnt = algorithm_trace.get("supporting_count", 0)
    con_cnt = algorithm_trace.get("contradicting_count", 0)
    tier1 = algorithm_trace.get("tier1_count", 0)
    avg_cred = algorithm_trace.get("avg_credibility", 0)
    evidence_count = algorithm_trace.get("evidence_count", 0)

    subclaim_block = ""
    if sub_claims:
        lines = "\n".join(
            f'  - "{sc["text"]}" → {sc["verdict"]} ({int(sc.get("confidence", 0) * 100)}%)'
            for sc in sub_claims
        )
        subclaim_block = f"\nSUBCLAIM BREAKDOWN:\n{lines}"

    article_block = (
        f"\nSUBMITTED ARTICLE EXCERPT: {article_context[:600]}"
        if article_context else ""
    )

    prompt = f"""You are a professional fact-checker writing a verification report.
A deterministic algorithm computed the verdict below. Write exactly 2-4 sentences explaining it.

CLAIM: {claim}{article_block}
ALGORITHM VERDICT: {verdict}
SUPPORT RATIO: {ratio:.2f}  (1.0=fully supported, 0.0=fully contradicted)
EVIDENCE COUNT: {evidence_count} sources analysed
SOURCES CONSULTED: {source_str}
SUPPORTING EVIDENCE ITEMS: {sup_cnt}
CONTRADICTING EVIDENCE ITEMS: {con_cnt}
HIGH-CREDIBILITY TIER-1 SOURCES: {tier1}
AVERAGE SOURCE CREDIBILITY: {avg_cred:.2f}{subclaim_block}

STRICT OUTPUT RULES:
- Output ONLY the 2-4 sentences.
- Do NOT start with "Here is", "Based on", or any intro phrase.
- Do NOT use bullet points, headers, or markdown.
- Do NOT mention confidence percentages — focus on evidence quality.
- Be specific: name source types (e.g. "fact-checkers", "major news outlets").
- Maximum 120 words."""

    system = (
        "You are a terse fact-checking engine. "
        "You output only the requested sentences with zero filler text."
    )

    try:
        raw, provider = await complete_text(
            prompt, system, max_tokens=settings.llm_max_tokens
        )
        text = _clean_llm_output(raw)
        if 20 <= len(text) <= 900:
            logger.info("[LLM] Explanation from %s ✅", provider)
            return text, provider
        logger.warning(
            "[LLM] %s output out of bounds (%d chars), using template",
            provider,
            len(text),
        )
    except Exception as exc:
        logger.warning("[LLM] All providers failed (%s) — using template", exc)

    # ── Final fallback ────────────────────────────────────────────────────────
    text = FALLBACK_TEMPLATES.get(verdict, FALLBACK_TEMPLATES["UNVERIFIED"])
    logger.info("[LLM] Using template fallback")
    return text, "template"
