import asyncio
import datetime as dt

import pytest

from config import settings
from credibility import get_credibility_score
from models import EvidenceItem
from pipeline.aggregator import aggregate
from pipeline.temporal import parse_datetime
from pipeline.verdict import compute_verdict
from sources import collector


@pytest.mark.parametrize("stance", ["SUPPORTING", "CONTRADICTING"])
def test_neutral_sources_cannot_corroborate_one_publisher(stance):
    evidence = [
        EvidenceItem("Title", "Excerpt", f"https://{host}/story", host, vote, 0.95)
        for host, vote in [("a.news.org", stance), ("b.news.org", stance), ("other.org", "NEUTRAL")]
    ]
    agg = aggregate(evidence)
    assert not agg.early_exit
    assert compute_verdict(agg, evidence)[0] == "UNVERIFIED"


@pytest.mark.parametrize("url", [
    "https://news.example/story/reuters.com",
    "https://bbc.com.example/story",
    "https://news.example/?link=www.gov",
    "https://notbbc.com",
])
def test_unrelated_domains_do_not_inherit_publisher_scores(url):
    assert get_credibility_score(url) == 0.40


def test_most_specific_publisher_wins():
    assert get_credibility_score("https://pubmed.ncbi.nlm.nih.gov/123") == 0.94
    assert get_credibility_score("https://news.bbc.co.uk/123") == 0.95


def test_dates_use_utc_before_comparing_event_days():
    assert parse_datetime("2025-01-02T02:00:00+05:30") == dt.datetime(2025, 1, 1, 20, 30)


def test_unknown_publication_date_stays_unknown():
    item = EvidenceItem("Title", "Excerpt", "https://example.org", "News")
    aggregate([item], "Breaking news today")
    assert item.published_at is None


def test_news_published_at_reaches_verdict(monkeypatch):
    import httpx

    async def respond(self, url, **kwargs):
        return httpx.Response(200, json={"status": "ok", "articles": [{
            "url": "https://example.com/story", "title": "A report",
            "publishedAt": "2024-04-01T18:00:00Z",
        }]})

    monkeypatch.setattr(settings, "news_api_key", "test")
    monkeypatch.setattr(httpx.AsyncClient, "get", respond)
    evidence = asyncio.run(collector._newsapi("claim", 1))
    agg = aggregate(evidence, "A new event in 2025")
    assert evidence[0].temporal_alignment < 0.5
    assert compute_verdict(agg, evidence)[2][0]["published_at"] == "2024-04-01"


def test_offline_collectors_never_query_publishers(monkeypatch):
    calls = []

    async def provider(*args):
        calls.append(args)
        return []

    async def no_cache(claim):
        return None

    monkeypatch.setattr(settings, "offline_mode", True)
    monkeypatch.setattr("cache.redis_client.get_cached_result", no_cache)
    for name in ("wikipedia", "googlenews", "factcheck", "newsapi", "gdelt", "duckduckgo", "reddit", "serpapi"):
        monkeypatch.setattr(collector, "_" + name, provider)
    asyncio.run(collector.collect_all_evidence("private claim"))
    for stage in (1, 2):
        asyncio.run(collector.collect_evidence_stage("private claim", stage))
    assert calls == []


def test_retrieval_timeout_preserves_completed_sources(monkeypatch):
    item = EvidenceItem("Title", "Excerpt", "https://example.org", "News")

    async def fast(*args):
        return [item]

    async def slow(*args):
        await asyncio.sleep(10)

    monkeypatch.setattr(settings, "offline_mode", False)
    monkeypatch.setattr(settings, "gather_timeout_seconds", 0.02)
    monkeypatch.setattr(collector, "_wikipedia", fast)
    monkeypatch.setattr(collector, "_googlenews", slow)
    monkeypatch.setattr(collector, "_factcheck", slow)
    monkeypatch.setattr(collector, "_newsapi", slow)
    assert asyncio.run(collector.collect_evidence_stage("claim", 1)) == [item]


def test_reddit_and_ddg_disabled_by_default(monkeypatch):
    import httpx

    assert settings.reddit_enabled is False
    assert settings.ddg_enabled is False

    async def fail_get(self, *args, **kwargs):
        raise AssertionError("HTTP should not be called for disabled scrapers")

    monkeypatch.setattr(httpx.AsyncClient, "get", fail_get)
    assert asyncio.run(collector._reddit("claim", 3)) == []
    assert asyncio.run(collector._duckduckgo("claim", 3)) == []


def test_gdelt_retries_connect_timeout_and_tags_headline_only(monkeypatch):
    import httpx

    attempts = []

    async def flaky_get(self, url, **kwargs):
        attempts.append(kwargs.get("timeout"))
        if len(attempts) == 1:
            raise httpx.ConnectTimeout("timed out")
        return httpx.Response(200, json={"articles": [{
            "url": "https://example.com/a",
            "title": "GDELT headline",
            "domain": "example.com",
            "seendate": "20260409T120000Z",
        }]})

    monkeypatch.setattr(settings, "gdelt_enabled", True)
    monkeypatch.setattr(settings, "gdelt_max_retries", 1)
    monkeypatch.setattr(httpx.AsyncClient, "get", flaky_get)
    items = asyncio.run(collector._gdelt("claim", 2))
    assert len(attempts) == 2
    assert isinstance(attempts[0], httpx.Timeout)
    assert len(items) == 1
    assert items[0].evidence_kind == "headline_only"


def test_googlenews_preserves_publisher_root_domain(monkeypatch):
    import httpx
    from pipeline.diversity import annotate_domains

    xml = """<rss><channel>
      <item>
        <title>Story one - Reuters</title>
        <link>https://news.google.com/rss/articles/abc</link>
        <source url="https://www.reuters.com">Reuters</source>
      </item>
      <item>
        <title>Story two - BBC</title>
        <link>https://news.google.com/rss/articles/def</link>
        <source url="https://www.bbc.co.uk">BBC</source>
      </item>
    </channel></rss>"""

    async def respond(self, url, **kwargs):
        return httpx.Response(200, text=xml)

    monkeypatch.setattr(settings, "google_news_rss_enabled", True)
    monkeypatch.setattr(httpx.AsyncClient, "get", respond)
    items = asyncio.run(collector._googlenews("claim", 2))
    annotate_domains(items)
    assert {i.root_domain for i in items} == {"reuters.com", "bbc.co.uk"}
    assert all(i.evidence_kind == "headline_only" for i in items)


def test_hf_402_reorders_auto_and_short_circuits(monkeypatch):
    import httpx
    from pipeline import embedder

    calls = {"hf": 0}

    def fake_post(self, url, **kwargs):
        calls["hf"] += 1
        return httpx.Response(402, json={"error": "credits required"})

    monkeypatch.setattr(settings, "embedding_provider", "auto")
    monkeypatch.setattr(settings, "hf_api_token", "hf_test")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(embedder, "_model", False)
    monkeypatch.setattr(embedder, "_model_checked", True)
    monkeypatch.setattr(embedder, "_hf_disabled_until", 0.0)
    monkeypatch.setattr(httpx.Client, "post", fake_post)

    assert embedder._resolve_order() == ["gemini", "local", "hf", "hashed"]
    v1 = embedder.embed_batch(["hello world"])
    v2 = embedder.embed_batch(["hello world again"])
    assert calls["hf"] == 1
    assert v1.shape == (1, 384) and v2.shape == (1, 384)


def test_openrouter_disables_reasoning_and_falls_back(monkeypatch):
    import httpx
    from services import llm_service
    from services.circuit_breaker import get_breaker

    seen = []
    breaker = get_breaker("openrouter")
    breaker.record_success()

    async def fake_post(self, url, **kwargs):
        req = httpx.Request("POST", url)
        payload = kwargs["json"]
        seen.append((payload["model"], "reasoning" in payload, payload.get("reasoning")))
        if payload["model"] == "bad-model":
            if "reasoning" in payload:
                return httpx.Response(400, request=req, json={"error": "unsupported reasoning param"})
            return httpx.Response(200, request=req, json={
                "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                "usage": {"completion_tokens_details": {"reasoning_tokens": 500}},
            })
        return httpx.Response(200, request=req, json={
            "choices": [{"message": {"content": "Verified answer."}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(settings, "openrouter_api_key", "sk-test")
    monkeypatch.setattr(settings, "openrouter_model", "bad-model")
    monkeypatch.setattr(settings, "openrouter_fallback_models", "good-model")
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    out = asyncio.run(llm_service._call_openrouter("prompt", "system"))
    assert out == "Verified answer."
    assert seen[0] == ("bad-model", True, {"effort": "none", "exclude": True})
    assert seen[1] == ("bad-model", False, None)
    assert seen[2] == ("good-model", True, {"effort": "none", "exclude": True})


def test_article_input_extracts_body_and_strips_boilerplate(monkeypatch):
    import media

    html = (
        "<html><head><title>Paper</title></head><body>"
        "<nav><p>Navigation links that should be skipped entirely.</p></nav>"
        "<script>var secret = 'ignore me completely';</script>"
        "<article><h1>Major Policy Update</h1>"
        "<p>The committee approved the revised budget framework after a six-hour debate.</p>"
        "</article></body></html>"
    )

    async def fake_download(url, limit):
        return html.encode("utf-8")

    monkeypatch.setattr(media, "download", fake_download)
    headline, body = asyncio.run(media.article_input("https://example.org/story"))
    assert headline == "Major Policy Update"
    assert "committee approved the revised budget" in body
    assert "Navigation links" not in body
    assert "secret" not in body
