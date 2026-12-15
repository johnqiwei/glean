from collections import Counter
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from glean_core.schemas.config import DigestConfig
from glean_core.services.article_language_service import ArticleLanguageService
from glean_core.services.digest_ranking import primary_source, rank_events
from glean_database.models import Entry

NOW = datetime(2026, 12, 15, tzinfo=UTC)


def story(title, feed, host="example.org", hours=0):
    return Entry(
        id=title,
        title=title,
        feed_id=feed,
        url=f"https://{host}/{title}",
        published_at=NOW - timedelta(hours=hours),
    )


def choose(entries, scores=None, groups=None, importance=None, history=None, prior=None, **kw):
    return rank_events(
        entries,
        scores or {},
        NOW,
        kw.get("limit", 3),
        history or [],
        kw.get("exposure", Counter()),
        groups or [],
        importance or {},
        prior or [],
        explore=kw.get("explore", False),
    )


def test_diversity_and_ceiling():
    stories = [story(t, "a") for t in ("Markets", "Robotics", "Software")]
    assert len(choose(stories)) == 2
    stories += [story("Banking", "b"), story("Trade", "c")]
    result = choose(stories, dict.fromkeys(["Markets", "Robotics", "Software"], 74))
    assert [p.entry.feed_id for p in result] == ["a", "b", "c"]
    # The cap still applies when the preferred source has much stronger scores.
    result = choose(stories, dict.fromkeys(["Markets", "Robotics", "Software"], 100))
    assert sum(p.entry.feed_id == "a" for p in result) == 2


def test_cross_language_cluster_and_primary_source():
    stories = [
        story("模型正式发布", "media"),
        story("Model launch", "lab", "openai.com"),
        story("Other event", "other"),
    ]
    picks = choose(stories, groups=[[0, 1]])
    assert len(picks) == 2 and picks[0].entry is stories[1]
    assert picks[0].related == stories[:1]
    assert not primary_source("https://openai.com.invalid.org/release")
    assert not primary_source("https://notopenai.com/release")
    assert primary_source("https://blog.openai.com/release")


def test_cross_category_suppression_and_local_fallback():
    stories = [
        story("跨语言重复报道", "a"),
        story("Markets fall after new taxes", "b"),
        story("Markets fall after new taxes - Newspaper", "c"),
    ]
    picks = choose(stories, groups=[[0, 3]], prior=["Earlier event"])
    assert len(picks) == 1 and picks[0].related == [stories[2]]
    assert choose(stories[1:], prior=[stories[1].title]) == []


def test_novelty_recency_and_impact():
    stories = [story("Older story", "a", hours=20), story("Fresh news", "b")]
    assert choose(stories)[0].entry is stories[1]
    assert choose(stories, importance={0: 90, 1: 20})[0].entry is stories[0]
    assert choose(stories, history=["Fresh news"])[0].entry is stories[0]


def test_exploration_has_quality_bound():
    stories = [story(t, t) for t in ("first", "second", "third", "rare")]
    exposure = Counter({"third": 9})
    close = choose(stories, {"rare": 41}, explore=True, exposure=exposure)
    assert close[-1].entry.id == "rare"
    far = choose(stories, {"rare": 5}, explore=True, exposure=exposure)
    assert far[-1].entry.id == "third"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        "invalid",
        '{"groups":[[0,99]],"high":[],"low":[]}',
        '{"groups":[[0,0]],"high":[],"low":[]}',
        '{"groups":[],"high":[0],"low":[0]}',
        '{"groups":[],"high":[true],"low":[]}',
    ],
)
async def test_untrusted_model_output_falls_back(response):
    service = ArticleLanguageService(DigestConfig(llm_api_key="test"))
    service._call_llm = AsyncMock(return_value=response)
    assert await service.analyze_headlines([story("Test", "a")], []) == ([], {})


@pytest.mark.asyncio
async def test_structured_classification_and_combined_summary():
    service = ArticleLanguageService(DigestConfig(llm_api_key="test"))
    service._call_llm = AsyncMock(
        side_effect=['{"groups":[[0,1]],"high":[1],"low":[]}', "联合摘要"]
    )
    stories = [story("First report", "a"), story("第二篇报道", "b")]
    assert await service.analyze_headlines(stories, []) == ([[0, 1]], {1: 90})
    assert await service.summarize_to_zh(stories[0], stories[1:]) == "联合摘要"
    assert "第二篇报道" in service._call_llm.call_args.args[1]


def test_distinct_model_versions_and_short_titles():
    stories = [
        story("Acme launches new model version 3.1", "a"),
        story("Acme launches new model version 3.2", "b"),
        story("Acme", "c"),
    ]
    assert len(choose(stories)) == 3


def test_low_impact_item_does_not_force_fill():
    assert not choose([story("Promotion", "a", hours=20)], importance={0: 20})


@pytest.mark.asyncio
async def test_headline_timeout(monkeypatch):
    model = ArticleLanguageService(DigestConfig(llm_api_key="test"))
    monkeypatch.setattr(model, "_call_llm", AsyncMock(side_effect=TimeoutError))
    assert await model.analyze_headlines([story("Test", "a")], []) == ([], {})


def test_reworded_event_without_model():
    stories = [
        story("G20 Live Updates: Divisions Over War in Ukraine as Putin Addresses Summit", "a"),
        story("Putin tells G20 Ukraine war is not an invasion", "b"),
        story("G20 leaders discuss global trade tariffs", "c"),
    ]
    picks = choose(stories)
    assert len(picks) == 2 and picks[0].related == [stories[1]]
