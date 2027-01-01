"""
backend/sources/collector.py
-------------------------------
Evidence collection from multiple FREE OSINT sources, in parallel.

FIX LOG:
  - Added `build_async_client()` async context manager — runtime.py imports
    it but it never existed, causing an ImportError.
  - Added `collect_evidence_stage(claim, stage, max_per_source, client)`
    which runtime.py calls for staged (2-pass) retrieval:
      Stage 1: Wikipedia + FactCheck + NewsAPI  (high credibility, fast)
      Stage 2: GDELT + DuckDuckGo + Reddit + SERP  (broader coverage)
    The shared `client` parameter lets the caller reuse a single
    httpx.AsyncClient across both stages (connection-pool efficiency).
"""

import asyncio
import hashlib
import inspect
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from typing import List, Optional

import httpx

from config import settings
from models import EvidenceItem
from credibility import get_credibility_score
from pipeline.claim_parser import build_search_query
from services.circuit_breaker import get_breaker, CircuitBreakerOpenError

logger = logging.getLogger(__name__)

_WIKI_UA = settings.wikipedia_user_agent

_SCRAPE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_TIMEOUT = settings.http_request_timeout_seconds


# ─────────────────────────────────────────────────────────────────────────────
# FIX: new async context manager — was imported by runtime.py but missing
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def build_async_client():
    """
    Shared httpx.AsyncClient for staged evidence collection.
    runtime.py uses:
        async with build_async_client() as client:
            stage1 = await collect_evidence_stage(claim, 1, client=client)
            stage2 = await collect_evidence_stage(claim, 2, client=client)
    """
    async with httpx.AsyncClient(
        timeout=_TIMEOUT,
        headers=_SCRAPE_HEADERS,
        follow_redirects=True,
    ) as client:
        yield client


# ─────────────────────────────────────────────────────────────────────────────
# FIX: staged collection — was imported by runtime.py but missing
# ─────────────────────────────────────────────────────────────────────────────

async def collect_evidence_stage(
    claim: str,
    stage: int,
    max_per_source: Optional[int] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> List[EvidenceItem]:
    """
    Two-pass retrieval strategy used by pipeline/runtime.py:

    Stage 1 — high-credibility, low-latency sources:
        Wikipedia, Google Fact Check, NewsAPI
    Stage 2 — broader coverage sources:
        GDELT, DuckDuckGo, Reddit, SERP API

    The caller typically checks the Stage-1 aggregation result; if
    confidence is already decisive it skips Stage 2 entirely.
    """
    if settings.offline_mode:
        return await _offline_fallback(claim) if stage == 1 else []

    max_r = max_per_source or settings.evidence_max_articles

    def invoke(source):
        # Keep adapters and test doubles compatible when they do not accept
        # the optional shared HTTP client argument.
        try:
            parameters = inspect.signature(source).parameters.values()
            accepts_client = any(
                parameter.name == "client" or parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            )
        except (TypeError, ValueError):
            accepts_client = False
        return source(claim, max_r, client=client) if accepts_client else source(claim, max_r)

    if stage == 1:
        tasks = [invoke(source) for source in (_wikipedia, _googlenews, _factcheck, _newsapi)]
    else:
        tasks = [invoke(source) for source in (_gdelt, _duckduckgo, _reddit, _serpapi)]

    return await _gather_sources(tasks)


@asynccontextmanager
async def _http_client(shared: Optional[httpx.AsyncClient], headers: Optional[dict] = None):
    """Reuse the caller's pooled AsyncClient when provided."""
    if shared is not None:
        yield shared
        return
    async with httpx.AsyncClient(
        timeout=_TIMEOUT,
        headers=headers or _SCRAPE_HEADERS,
        follow_redirects=True,
    ) as client:
        yield client


async def _gather_sources(sources) -> List[EvidenceItem]:
    """Keep completed evidence even if another provider times out."""
    tasks = [asyncio.create_task(source) for source in sources]
    try:
        _, pending = await asyncio.wait(tasks, timeout=settings.gather_timeout_seconds)
        if pending:
            logger.warning("[Collector] %d sources timed out", len(pending))
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)

    items: List[EvidenceItem] = []
    for r in results:
        if isinstance(r, list):
            items.extend(r)
        elif isinstance(r, Exception):
            logger.warning(f"[Collector] Task error: {r}")

    return _dedup(items)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    return (
        text.replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&#39;", "'")
            .replace("&quot;", '"')
            .strip()
    )


def _top_sentences(text: str, n: int = None) -> str:
    n = n or settings.evidence_max_sentences
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[:n]).strip()


def _dedup(items: List[EvidenceItem]) -> List[EvidenceItem]:
    by_url: dict = {}
    for item in sorted(items, key=lambda e: e.credibility, reverse=True):
        url_key = hashlib.md5(item.url.lower().strip("/").encode()).hexdigest()
        if url_key not in by_url:
            by_url[url_key] = item
    return list(by_url.values())


def _build_item(
    title: str,
    snippet: str,
    url: str,
    source: str,
    cred_override: float = None,
    published_at=None,
    evidence_kind: str = "snippet",
    source_domain: str = "",
) -> EvidenceItem:
    cred = cred_override if cred_override is not None else get_credibility_score(url, source)
    snippet = _top_sentences(_strip_html(snippet))
    return EvidenceItem(
        title=title[:200],
        snippet=snippet[:1000],
        url=url,
        source=source,
        credibility=cred,
        published_at=published_at,
        evidence_kind=evidence_kind,
        source_domain=source_domain,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 1: Wikipedia
# ─────────────────────────────────────────────────────────────────────────────

async def _wikipedia(claim: str, max_results: int, client: Optional[httpx.AsyncClient] = None) -> List[EvidenceItem]:
    breaker = get_breaker("wikipedia", fail_max=5, reset_timeout=120)
    results: List[EvidenceItem] = []
    query = build_search_query(claim, max_terms=6)
    try:
        async with breaker:
            headers = {"User-Agent": _WIKI_UA}
            async with _http_client(client, headers=headers) as c:
                search_resp = await c.get(
                    "https://en.wikipedia.org/w/api.php",
                    headers=headers,
                    params={
                        "action": "query", "list": "search",
                        "srsearch": query[:200], "srlimit": max_results,
                        "srwhat": "text", "format": "json",
                    },
                )
                search_resp.raise_for_status()
                hits = search_resp.json().get("query", {}).get("search", [])
                if not hits:
                    return results

                page_ids = "|".join(str(h["pageid"]) for h in hits[:max_results])
                extract_resp = await c.get(
                    "https://en.wikipedia.org/w/api.php",
                    headers=headers,
                    params={
                        "action": "query", "pageids": page_ids,
                        "prop": "extracts|info", "exintro": True,
                        "explaintext": True, "inprop": "url", "format": "json",
                    },
                )
                extract_resp.raise_for_status()
                pages = extract_resp.json().get("query", {}).get("pages", {})

                for hit in hits[:max_results]:
                    pid = str(hit["pageid"])
                    page = pages.get(pid, {})
                    extract = page.get("extract", "") or hit.get("snippet", "")
                    url = page.get("fullurl") or (
                        f"https://en.wikipedia.org/wiki/"
                        f"{urllib.parse.quote(hit['title'].replace(' ', '_'))}"
                    )
                    ev_kind = (
                        "full_article"
                        if len(extract.strip()) >= settings.quality_gate_min_snippet_chars
                        else "snippet"
                    )
                    results.append(_build_item(
                        hit["title"], extract[:2000], url, "Wikipedia", 0.65,
                        evidence_kind=ev_kind,
                    ))
    except CircuitBreakerOpenError:
        logger.warning("[Wikipedia] Circuit OPEN")
    except Exception as e:
        logger.warning(f"[Wikipedia] Error: {e}")
    logger.info(f"[Wikipedia] {len(results)} items")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 1b: Google News RSS (free, no key, reliable)
# ─────────────────────────────────────────────────────────────────────────────

async def _googlenews(claim: str, max_results: int, client: Optional[httpx.AsyncClient] = None) -> List[EvidenceItem]:
    if not settings.google_news_rss_enabled:
        return []
    breaker = get_breaker("google_news_rss", fail_max=3, reset_timeout=60)
    results: List[EvidenceItem] = []
    query = build_search_query(claim, max_terms=8)
    try:
        async with breaker:
            async with _http_client(client) as c:
                resp = await c.get(
                    "https://news.google.com/rss/search",
                    params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                )
                if resp.status_code != 200:
                    logger.warning("[GoogleNews] HTTP %s", resp.status_code)
                    return results
                root = ET.fromstring(resp.text)
                for entry in root.findall("./channel/item")[:max_results]:
                    raw_title = (entry.findtext("title") or "").strip()
                    link = (entry.findtext("link") or "").strip()
                    pub_date = (entry.findtext("pubDate") or "").strip() or None
                    desc = _strip_html(entry.findtext("description") or "")
                    source_el = entry.find("source")
                    source_name = (source_el.text.strip() if source_el is not None and source_el.text else "")
                    source_url = source_el.attrib.get("url", "") if source_el is not None else ""
                    if not raw_title or not link:
                        continue
                    title = raw_title
                    if " - " in raw_title and source_name:
                        parts = raw_title.rsplit(" - ", 1)
                        if parts[1].strip().lower() == source_name.lower():
                            title = parts[0].strip()
                    cred = get_credibility_score(source_url or link, source_name or "Google News")
                    has_desc = bool(desc and desc != raw_title)
                    snippet = desc if has_desc else f"{title}. Reported by {source_name or 'news outlet'}."
                    pub_domain = urllib.parse.urlparse(source_url).netloc if source_url else ""
                    results.append(_build_item(
                        title,
                        snippet,
                        link,
                        source_name or "Google News",
                        cred_override=cred,
                        published_at=pub_date,
                        evidence_kind="snippet" if has_desc else "headline_only",
                        source_domain=pub_domain,
                    ))
    except CircuitBreakerOpenError:
        logger.warning("[GoogleNews] Circuit OPEN")
    except Exception as e:
        logger.warning("[GoogleNews] Request failed (%s): %r", type(e).__name__, e)
    logger.info(f"[GoogleNews] {len(results)} items")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 2: Google Fact Check
# ─────────────────────────────────────────────────────────────────────────────

async def _factcheck(claim: str, max_results: int, client: Optional[httpx.AsyncClient] = None) -> List[EvidenceItem]:
    api_key = settings.google_factcheck_api_key
    if not api_key:
        return []
    breaker = get_breaker("factcheck", fail_max=3, reset_timeout=60)
    results: List[EvidenceItem] = []
    try:
        async with breaker:
            async with _http_client(client) as c:
                resp = await c.get(
                    "https://factchecktools.googleapis.com/v1alpha1/claims:search",
                    params={"query": claim[:200], "key": api_key, "pageSize": max_results},
                )
                if resp.status_code != 200:
                    logger.warning("[FactCheck] HTTP %s: %s", resp.status_code, resp.text[:160])
                    return results
                data = resp.json()
                for ci in data.get("claims", []):
                    for review in ci.get("claimReview", []):
                        publisher = review.get("publisher", {}).get("name", "Fact Checker")
                        rating = review.get("textualRating", "Unknown")
                        url = review.get("url", "")
                        if not url:
                            continue
                        snippet = (
                            f"Fact-check by {publisher}: Rating = '{rating}'. "
                            f"Claim reviewed: {ci.get('text', '')[:200]}"
                        )
                        results.append(_build_item(
                            f"{publisher}: {rating}", snippet, url, publisher, 0.93, review.get("reviewDate"),
                            evidence_kind="fact_check",
                        ))
    except CircuitBreakerOpenError:
        logger.warning("[FactCheck] Circuit OPEN")
    except Exception as e:
        logger.warning(f"[FactCheck] Error: {e}")
    logger.info(f"[FactCheck] {len(results)} items")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 3: GDELT
# ─────────────────────────────────────────────────────────────────────────────

async def _gdelt(claim: str, max_results: int, client: Optional[httpx.AsyncClient] = None) -> List[EvidenceItem]:
    if not settings.gdelt_enabled:
        return []
    breaker = get_breaker("gdelt", fail_max=3, reset_timeout=60)
    results: List[EvidenceItem] = []
    query = build_search_query(claim, max_terms=6)
    try:
        async with breaker:
            gdelt_timeout = httpx.Timeout(
                connect=10.0,
                read=float(settings.gdelt_timeout_seconds),
                write=5.0,
                pool=5.0,
            )
            max_retries = max(0, settings.gdelt_max_retries)
            resp = None
            async with _http_client(client) as c:
                for attempt in range(max_retries + 1):
                    try:
                        resp = await c.get(
                            "https://api.gdeltproject.org/api/v2/doc/doc",
                            params={
                                "query": query[:200], "mode": "artlist",
                                "maxrecords": max_results, "format": "json",
                                "sort": "DateDesc", "sourcelang": "english",
                            },
                            timeout=gdelt_timeout,
                        )
                        if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                            await asyncio.sleep(0.6 * (attempt + 1))
                            continue
                        break
                    except (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ConnectError):
                        if attempt >= max_retries:
                            raise
                        await asyncio.sleep(0.6 * (attempt + 1))
                if resp is None or resp.status_code != 200:
                    code = resp.status_code if resp is not None else "none"
                    body = resp.text[:200].replace("\n", " ") if resp is not None else ""
                    logger.warning("[GDELT] Request returned HTTP %s: %s", code, body)
                    return results
                for article in (resp.json().get("articles") or [])[:max_results]:
                    url = article.get("url", "")
                    title = article.get("title", "")
                    source = article.get("domain", "GDELT")
                    if not url or not title:
                        continue
                    seen = article.get("seendate", "")
                    snippet = f"{title}. Reported by {source}. Indexed: {seen[:8]}."
                    results.append(_build_item(
                        title, snippet, url, source, evidence_kind="headline_only",
                    ))
    except CircuitBreakerOpenError:
        logger.warning("[GDELT] Circuit OPEN")
    except Exception as e:
        logger.warning("[GDELT] Request failed (%s): %r", type(e).__name__, e)
    logger.info(f"[GDELT] {len(results)} items")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 4: NewsAPI
# ─────────────────────────────────────────────────────────────────────────────

async def _newsapi(claim: str, max_results: int, client: Optional[httpx.AsyncClient] = None) -> List[EvidenceItem]:
    api_key = settings.news_api_key
    if not api_key:
        return []
    breaker = get_breaker("newsapi", fail_max=3, reset_timeout=60)
    results: List[EvidenceItem] = []
    query = build_search_query(claim, max_terms=6)
    try:
        async with breaker:
            async with _http_client(client) as c:
                resp = await c.get(
                    "https://newsapi.org/v2/everything",
                    params={
                        "q": query[:100], "language": "en",
                        "sortBy": "relevancy", "pageSize": max_results,
                        "apiKey": api_key,
                    },
                )
                data = resp.json()
                if data.get("status") != "ok":
                    logger.warning(f"[NewsAPI] Error: {data.get('message')}")
                    return []
                for article in (data.get("articles") or [])[:max_results]:
                    url = article.get("url", "")
                    title = article.get("title", "")
                    if not url or not title or title == "[Removed]":
                        continue
                    snippet = article.get("description") or article.get("content") or ""
                    results.append(_build_item(
                        title, snippet, url,
                        (article.get("source") or {}).get("name") or "NewsAPI",
                        published_at=article.get("publishedAt"),
                    ))
    except CircuitBreakerOpenError:
        logger.warning("[NewsAPI] Circuit OPEN")
    except Exception as e:
        logger.warning(f"[NewsAPI] Error: {e}")
    logger.info(f"[NewsAPI] {len(results)} items")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 5: DuckDuckGo
# ─────────────────────────────────────────────────────────────────────────────

async def _duckduckgo(claim: str, max_results: int, client: Optional[httpx.AsyncClient] = None) -> List[EvidenceItem]:
    if not settings.ddg_enabled:
        return []
    breaker = get_breaker("duckduckgo", fail_max=5, reset_timeout=120)
    results: List[EvidenceItem] = []
    try:
        async with breaker:
            async with _http_client(client) as c:
                resp = await c.get(
                    "https://html.duckduckgo.com/html/",
                    params={"q": claim[:200], "kl": "us-en"},
                )
                if resp.status_code != 200:
                    logger.warning("[DDG] HTTP %s (likely rate-limited/blocked)", resp.status_code)
                    return results
                blocks = re.findall(
                    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>'
                    r'.*?<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
                    resp.text,
                    re.DOTALL,
                )
                if not blocks:
                    logger.warning("[DDG] 0 parsed results (possible CAPTCHA/layout change)")
                for url_enc, title_html, snippet_html in blocks[:max_results]:
                    url = _extract_ddg_url(url_enc)
                    title = _strip_html(title_html)
                    snippet = _strip_html(snippet_html)
                    if not url or not title:
                        continue
                    results.append(_build_item(title, snippet, url, "DuckDuckGo"))
    except CircuitBreakerOpenError:
        logger.warning("[DDG] Circuit OPEN")
    except Exception as e:
        logger.warning(f"[DDG] Error: {e}")
    logger.info(f"[DDG] {len(results)} items")
    return results


def _extract_ddg_url(raw: str) -> str:
    try:
        parsed = urllib.parse.urlparse(raw)
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs:
            return urllib.parse.unquote(qs["uddg"][0])
        return urllib.parse.unquote(raw)
    except Exception:
        return raw


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 6: Reddit
# ─────────────────────────────────────────────────────────────────────────────

async def _reddit(claim: str, max_results: int, client: Optional[httpx.AsyncClient] = None) -> List[EvidenceItem]:
    if not settings.reddit_enabled:
        return []
    reddit_ua = f"OSINT-Verify/1.0 Python/httpx (research; contact {settings.wikipedia_email})"
    breaker = get_breaker("reddit", fail_max=3, reset_timeout=120)
    results: List[EvidenceItem] = []
    try:
        async with breaker:
            keywords = build_search_query(claim, max_terms=6)
            async with _http_client(client, headers={"User-Agent": reddit_ua}) as c:
                resp = await c.get(
                    "https://www.reddit.com/search.json",
                    headers={"User-Agent": reddit_ua},
                    params={"q": keywords, "sort": "relevance", "t": "month", "limit": max_results * 2},
                )
                if resp.status_code != 200:
                    logger.warning("[Reddit] HTTP %s (likely rate-limited/blocked)", resp.status_code)
                    return results
                for post in (resp.json().get("data", {}).get("children", []))[:max_results]:
                    pd = post.get("data", {})
                    title = pd.get("title", "")
                    url = pd.get("url", "")
                    if not title or not url or pd.get("score", 0) < 5:
                        continue
                    sub = pd.get("subreddit", "")
                    snippet = f"Reddit r/{sub} — {title}. Upvotes: {pd.get('score', 0)}. {pd.get('selftext','')[:300]}"
                    results.append(_build_item(
                        f"[Reddit r/{sub}] {title}", snippet,
                        f"https://reddit.com{pd.get('permalink', '')}",
                        f"Reddit r/{sub}", 0.30, pd.get("created_utc"),
                    ))
    except CircuitBreakerOpenError:
        logger.warning("[Reddit] Circuit OPEN")
    except Exception as e:
        logger.warning(f"[Reddit] Error: {e}")
    logger.info(f"[Reddit] {len(results)} items")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE 7: SERP API
# ─────────────────────────────────────────────────────────────────────────────

async def _serpapi(claim: str, max_results: int, client: Optional[httpx.AsyncClient] = None) -> List[EvidenceItem]:
    api_key = settings.serp_api_key
    if not api_key:
        return []
    breaker = get_breaker("serpapi", fail_max=3, reset_timeout=60)
    results: List[EvidenceItem] = []
    try:
        async with breaker:
            async with _http_client(client) as c:
                resp = await c.get(
                    "https://serpapi.com/search",
                    params={
                        "q": claim[:100], "api_key": api_key,
                        "engine": "google", "num": max_results, "hl": "en",
                    },
                )
                if resp.status_code != 200:
                    logger.warning("[SERP] HTTP %s: %s", resp.status_code, resp.text[:160])
                    return results
                data = resp.json()
                for r in (data.get("organic_results") or [])[:max_results]:
                    url = r.get("link", "")
                    snippet = r.get("snippet", "")
                    title = r.get("title", "")
                    if not url or not snippet:
                        continue
                    results.append(_build_item(
                        title, snippet, url,
                        r.get("source") or urllib.parse.urlparse(url).netloc,
                    ))
    except CircuitBreakerOpenError:
        logger.warning("[SERP] Circuit OPEN")
    except Exception as e:
        logger.warning(f"[SERP] Error: {e}")
    logger.info(f"[SERP] {len(results)} items")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# OFFLINE FALLBACK
# ─────────────────────────────────────────────────────────────────────────────

async def _offline_fallback(claim: str) -> List[EvidenceItem]:
    try:
        from cache.redis_client import get_cached_result
        cached = await get_cached_result(claim)
        if not cached:
            return []
        items = []
        for s in cached.get("sources", [])[:5]:
            items.append(EvidenceItem(
                title=s.get("title") or s.get("name", "Cached source"),
                snippet=cached.get("explanation", "Cached evidence.")[:500],
                url=s.get("url", ""),
                source=s.get("source") or s.get("name", "cache"),
                credibility=float(s.get("credibility_score", s.get("credibility", 0.5))),
            ))
        logger.info(f"[Offline] {len(items)} items from cache")
        return items
    except Exception as e:
        logger.warning(f"[Offline] Cache fallback error: {e}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

async def collect_all_evidence(
    claim: str,
    max_per_source: Optional[int] = None,
) -> List[EvidenceItem]:
    """
    Gather evidence from all free OSINT sources in parallel.
    Used by the compatibility shim in main.py and tasks.py.
    """
    max_r = max_per_source or settings.evidence_max_articles

    logger.info(
        f"[Collector] Claim: '{claim[:60]}' | "
        f"offline={settings.offline_mode} | max_per_source={max_r}"
    )

    if settings.offline_mode:
        return await _offline_fallback(claim)

    async with build_async_client() as client:
        return await _gather_sources([
            _wikipedia(claim, max_r, client=client),
            _googlenews(claim, max_r, client=client),
            _factcheck(claim, max_r, client=client),
            _gdelt(claim, max_r, client=client),
            _newsapi(claim, max_r, client=client),
            _duckduckgo(claim, max_r, client=client),
            _reddit(claim, max_r, client=client),
            _serpapi(claim, max_r, client=client),
        ])
