from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from arq import Retry
from sqlalchemy import select

from glean_core.schemas.config import DigestConfig, FeishuConfig, VectorizationStatus
from glean_core.services import daily_digest_service as digest
from glean_database.models import DigestItem, Entry, Feed, Subscription, User
from glean_vector.services.embedding_service import EmbeddingService
from glean_worker.tasks import embedding_worker as worker
from glean_worker.tasks import feed_fetcher as fetcher


@pytest.fixture
def context(db_session, monkeypatch):
    events = []

    @asynccontextmanager
    async def session():
        yield db_session
        await db_session.commit()
        events.append("commit")

    for module in (worker, fetcher):
        monkeypatch.setattr(module, "get_session_context", session)
    monkeypatch.setattr(fetcher, "_is_vectorization_enabled", AsyncMock(return_value=True))
    config = SimpleNamespace(status=VectorizationStatus.IDLE)
    monkeypatch.setattr(
        worker, "_check_vectorization_enabled", AsyncMock(return_value=(True, config))
    )
    redis = AsyncMock()
    redis.enqueue_job.side_effect = lambda *a, **kw: events.append("publish") or True
    return {"redis": redis, "milvus_client": AsyncMock(), "events": events}


def article(number):
    return SimpleNamespace(
        url=f"https://example.org/{number}",
        guid=str(number),
        title="Report",
        author="作" * 250,
        content=None,
        summary=None,
        has_full_content=True,
        published_at=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["normal", "redis_down", "flush_error"])
async def test_fetch_transaction(db_session, context, monkeypatch, mode):
    feed = Feed(url="https://example.org/feed")
    db_session.add(feed)
    await db_session.commit()
    feed_id = feed.id
    user = User(email="reader@example.org", name="Reader", is_active=True)
    db_session.add(user)
    await db_session.flush()
    db_session.add(Subscription(user_id=user.id, feed_id=feed_id))
    await db_session.commit()
    articles = [article(1), article(2)]
    if mode == "flush_error":
        articles[1].guid = "x" * 501
    if mode == "redis_down":
        context["redis"].enqueue_job.side_effect = ConnectionError()
    parsed = SimpleNamespace(
        title="Example",
        description=None,
        site_url=None,
        language=None,
        icon_url=None,
        entries=articles,
    )
    monkeypatch.setattr(fetcher, "fetch_feed", AsyncMock(return_value=(b"", {"etag": "v2"})))
    monkeypatch.setattr(fetcher, "parse_feed", AsyncMock(return_value=parsed))
    result = await fetcher.fetch_feed_task(context, feed_id)
    rows = (await db_session.scalars(select(Entry))).all()
    await db_session.refresh(feed)
    if mode == "flush_error":
        assert result["status"] == "error"
        assert not rows and feed.etag is None and feed.error_count == 1
        assert feed.next_fetch_at > datetime.now(UTC)
        context["redis"].enqueue_job.assert_not_awaited()
    else:
        assert len(rows) == result["new_entries"] == 2
        assert all(e.author == "作" * 200 and e.embedding_status == "pending" for e in rows)
        if mode == "normal":
            assert context["events"] == ["commit", "publish", "publish"]
        else:
            assert feed.error_count == 0 and feed.etag == "v2"


@pytest.mark.asyncio
async def test_pending_window_and_rebuild(db_session, context, monkeypatch):
    feed = Feed(url="https://example.org/feed")
    db_session.add(feed)
    await db_session.flush()
    now = datetime.now(UTC)
    for minutes, status in [
        (1, "pending"),
        (10, "pending"),
        (20, "pending"),
        (8, "done"),
        (9, "failed"),
        (22000, "pending"),
    ]:
        db_session.add(
            Entry(
                id=str(minutes),
                feed_id=feed.id,
                url=str(minutes),
                title="Test",
                created_at=now - timedelta(minutes=minutes),
                embedding_status=status,
            )
        )
    await db_session.commit()
    assert await worker.recover_pending_embeddings(context, 1) == {"queued": 1}
    context["redis"].enqueue_job.assert_awaited_once_with(
        "generate_entry_embedding", "10", _job_id="recover:10"
    )
    assert await worker.recover_pending_embeddings(context) == {"queued": 2}
    worker._check_vectorization_enabled.return_value[1].status = VectorizationStatus.REBUILDING
    assert await worker.recover_pending_embeddings(context) == {"queued": 0}


@pytest.mark.asyncio
async def test_retry_after_commit_then_stop(context, monkeypatch):
    monkeypatch.setattr(worker, "_load_embedding_settings", AsyncMock(return_value=(Mock(), 1)))
    monkeypatch.setattr(worker, "EmbeddingClient", Mock(return_value=AsyncMock()))
    monkeypatch.setattr(EmbeddingService, "generate_embedding", AsyncMock(return_value=False))
    with pytest.raises(Retry):
        await worker.generate_entry_embedding(context, "id")
    assert context["events"] == ["commit"]
    context["job_try"] = 3
    assert not (await worker.generate_entry_embedding(context, "id"))["success"]


@pytest.mark.asyncio
async def test_embedding_byte_limit_and_duplicate(db_session):
    feed = Feed(url="https://example.org/feed")
    entry = Entry(feed=feed, url="https://example.org/1", title="Report", author="作" * 200)
    db_session.add(entry)
    await db_session.commit()
    client, milvus = AsyncMock(), AsyncMock()
    client.generate_embedding.return_value = ([0.1], {})
    service = EmbeddingService(db_session, client, milvus)
    assert await service.generate_embedding(entry.id)
    assert await service.generate_embedding(entry.id)
    milvus.insert_entry_embedding.assert_awaited_once()
    assert milvus.insert_entry_embedding.call_args.kwargs["author"] == "作" * 66


@pytest.mark.asyncio
async def test_digest_without_vectors(db_session, monkeypatch):
    user = User(email="fallback@example.org", name="Reader", is_active=True)
    feed = Feed(url="https://example.org/feed", title="Example")
    db_session.add_all([feed, user])
    await db_session.flush()
    entry = Entry(
        feed_id=feed.id,
        title="Report",
        url="https://example.org/1",
        published_at=datetime.now(UTC) - timedelta(hours=1),
    )
    db_session.add_all([entry, Subscription(user_id=user.id, feed_id=feed.id)])
    await db_session.commit()
    service = digest.DailyDigestService(db_session)
    monkeypatch.setattr(
        service.config_service,
        "get",
        AsyncMock(
            side_effect=[
                DigestConfig(enabled=True),
                FeishuConfig(enabled=True, news_chat_id="mock"),
            ]
        ),
    )
    language = AsyncMock()
    language.analyze_headlines.return_value = ([], {})
    language.summarize_to_zh.return_value = "摘要"
    language.translate_title.return_value = "标题"
    monkeypatch.setattr(digest, "ArticleLanguageService", Mock(return_value=language))
    bot = AsyncMock()
    bot.send_rich_text_message.return_value = "mock"
    monkeypatch.setattr(digest, "FeishuBotClient", Mock(return_value=bot))
    run = await service.generate_digest_for_user(user.id, None)
    assert run.status == "sent"
    item = (await db_session.scalars(select(DigestItem))).one()
    assert item.entry_id == entry.id and 0 < item.score <= 100


@pytest.mark.asyncio
async def test_unsubscribed_feed_skipped_and_retained(db_session, context, monkeypatch):
    from glean_worker.tasks import ingestion_health

    monkeypatch.setattr(ingestion_health, "get_session_context", fetcher.get_session_context)
    monkeypatch.setattr(fetcher, "fetch_feed", AsyncMock())
    feed = Feed(url="https://example.org/orphan")
    db_session.add(feed)
    await db_session.commit()
    assert (await fetcher.fetch_all_feeds(context))["feeds_queued"] == 0
    assert (await fetcher.fetch_feed_task(context, feed.id))["status"] == "unsubscribed"
    fetcher.fetch_feed.assert_not_awaited()
    assert (await ingestion_health.check_ingestion(context))["inactive_sources"] == 1
    user = User(email="resume@example.org", name="Reader", is_active=True)
    db_session.add(user)
    await db_session.flush()
    db_session.add(Subscription(user_id=user.id, feed_id=feed.id))
    await db_session.commit()
    assert (await fetcher.fetch_all_feeds(context))["feeds_queued"] == 1
    report = await ingestion_health.check_ingestion(context)
    assert report["subscribed"] == 1 and report["fresh_success"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [True, False])
async def test_digest_cold_start(db_session, monkeypatch, available):
    from glean_core.services import SimpleScoreService
    from glean_vector.services.score_service import ScoreService
    from glean_worker.tasks import daily_digest

    config = SimpleNamespace(enabled=True, status=VectorizationStatus.IDLE)
    monkeypatch.setattr(daily_digest.TypedConfigService, "get", AsyncMock(return_value=config))
    client = Mock()
    client.load_existing_collections.return_value = available
    service = await daily_digest._resolve_score_service({"milvus_client": client}, db_session)
    assert isinstance(service, ScoreService if available else SimpleScoreService)
    client.load_existing_collections.assert_called_once()
    client.ensure_collections.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_alias", [False, True])
async def test_multisource_post_and_delivery_check(db_session, context, monkeypatch, use_alias):
    from glean_worker.tasks import ingestion_health

    user = User(email="digest@example.org", name="Reader", is_active=True)
    feeds = [Feed(url=f"https://example.org/{n}", title=f"Source {n}") for n in (1, 2)]
    other = User(email="other@example.org", name="Other", is_active=True)
    db_session.add_all([user, other, *feeds])
    await db_session.flush()
    now = datetime.now(UTC)
    for feed, title, host in zip(
        feeds, ["New model release", "模型正式发布"], ["openai.com", "example.org"], strict=True
    ):
        db_session.add(Subscription(user_id=other.id, feed_id=feed.id, custom_title="Private"))
        db_session.add(
            Subscription(
                user_id=user.id,
                feed_id=feed.id,
                custom_title=f"Alias {feed.title}" if use_alias else "  ",
            )
        )
        db_session.add(
            Entry(
                feed_id=feed.id,
                title=title,
                url=f"https://{host}/story",
                published_at=now - timedelta(hours=1),
            )
        )
    await db_session.commit()

    config = DigestConfig(
        enabled=True,
        user_ids=[user.id],
        timezone="UTC",
        daily_hour=(now.hour - 2) % 24,
        top_per_category=3,
    )
    service = digest.DailyDigestService(db_session)
    monkeypatch.setattr(
        service.config_service,
        "get",
        AsyncMock(side_effect=[config, FeishuConfig(enabled=True, news_chat_id="mock")]),
    )
    language = AsyncMock()
    language.analyze_headlines.return_value = ([[0, 1]], {0: 90})
    language.summarize_to_zh.return_value = "联合摘要"
    language.translate_title.return_value = "模型发布"
    monkeypatch.setattr(digest, "ArticleLanguageService", Mock(return_value=language))
    bot = AsyncMock()
    bot.send_rich_text_message.return_value = "mock-message"
    monkeypatch.setattr(digest, "FeishuBotClient", Mock(return_value=bot))
    run = await service.generate_digest_for_user(user.id, None)
    assert run.status == "sent"
    language.summarize_to_zh.assert_awaited_once()
    bot.send_rich_text_message.assert_awaited_once()
    post = bot.send_rich_text_message.call_args.kwargs["content"]
    links = [node["href"] for row in post for node in row if node["tag"] == "a"]
    assert links == ["https://openai.com/story", "https://example.org/story"]
    labels = "".join(node["text"] for row in post for node in row)
    prefix = "Alias " if use_alias else ""
    assert f"来源：{prefix}Source 1" in labels and f"相关报道：{prefix}Source 2" in labels
    assert "Private" not in labels
    monkeypatch.setattr(ingestion_health, "get_session_context", fetcher.get_session_context)
    monkeypatch.setattr(ingestion_health.TypedConfigService, "get", AsyncMock(return_value=config))
    report = await ingestion_health.check_ingestion(context)
    assert report["unconfirmed_digests"] == 0
    assert report["delivery"]["messages"] == report["delivery"]["items"] == 1
    assert report["delivery"]["max_same_feed_per_category"] == 1
