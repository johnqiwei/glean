"""
Unit tests for Daily Digest Service and Article Language Service.
"""

from unittest.mock import AsyncMock

import pytest

from glean_core.schemas.config import DigestConfig
from glean_core.services.article_language_service import (
    ArticleLanguageService,
    clean_html_to_text,
    clean_summary_output,
    filter_detail_source_text,
    select_summary_source,
)
from glean_core.services.daily_digest_service import (
    DailyDigestService,
    is_similar_story,
    normalize_digest_title,
    normalize_digest_url,
)
from glean_database.models import Entry, Feed, Folder, Subscription, User


def test_select_summary_source_uses_full_text_when_rss_lede_is_cut_off():
    lede = "In this article, you will learn how to evaluate LLM applications and..."
    article = "In this article, you will learn how to evaluate LLM applications. " + ("Full section. " * 40)

    source = select_summary_source(lede, f"<p>{article}</p>", "Evaluating RAG")

    assert "Full section." in source
    assert not source.endswith("...")
    assert "Text truncated" not in source


def test_clean_summary_output_drops_agent_narration():
    raw = (
        "材料只有导语，我先核对原文再写摘要。"
        "ArtCraft借助人工智能，将Photoshop改写为可公开获取源代码的软件。"
        "核心事实是，该公司用AI复刻Photoshop并改为开源。"
    )

    assert clean_summary_output(raw) == (
        "ArtCraft借助人工智能，将Photoshop改写为可公开获取源代码的软件。"
        "核心事实是，该公司用AI复刻Photoshop并改为开源。"
    )


def test_clean_summary_output_drops_refusal():
    raw = (
        "正文在 “evaluating RAG systems and...” 处截断，只剩标题和一句导语，"
        "无法据此写出 120–200 字、且包含核心事实与结论的摘要。\n"
        "请贴出全文（或至少各节要点），再按你的字数要求生成摘要。"
    )

    assert clean_summary_output(raw) == ""


def test_clean_html_to_text():
    """Verify HTML tags stripping and link transformation."""
    raw_html = (
        "<h1>Hello World</h1>"
        "<p>This is a paragraph with <a href='https://example.com'>a link</a> and a second sentence.</p>"
        "<script>console.log('strip me')</script>"
        "<div>Some extra text in a div.</div>"
    )
    cleaned = clean_html_to_text(raw_html)
    assert "Hello World" in cleaned
    assert "a link (https://example.com)" in cleaned
    assert "console.log" not in cleaned
    assert "Some extra text in a div." in cleaned


def test_filter_detail_source_text_removes_trailing_newsletter_sections():
    """Verify unrelated newsletter roundup sections are not sent for detail translation."""
    source_text = "\n\n".join(
        [
            "Main article headline",
            "This paragraph belongs to the requested n13 article.",
            "AINews网站",
            "Subscribe and visit our site for more AI news.",
            "AI Twitter Recap",
            "A separate social recap that should not be returned.",
        ]
    )

    filtered = filter_detail_source_text(source_text, title="Main article headline")

    assert "This paragraph belongs to the requested n13 article." in filtered
    assert "AINews网站" not in filtered
    assert "AI Twitter Recap" not in filtered


@pytest.mark.asyncio
async def test_translate_fulltext_filters_unrelated_sections_before_llm(monkeypatch):
    """Verify the Feishu detail translation prompt receives only the requested article body."""
    config = DigestConfig(
        llm_api_key="fake-key",
        llm_base_url="https://api.deepseek.com",
        llm_model="deepseek-v4-flash",
    )
    service = ArticleLanguageService(config)

    mock_call = AsyncMock(return_value="正文翻译")
    monkeypatch.setattr(service, "_call_llm", mock_call)

    entry = Entry(
        title="Requested Article",
        summary=None,
        content=(
            "<article><h1>Requested Article</h1>"
            "<p>Requested article body.</p>"
            "<h2>AI Twitter Recap</h2>"
            "<p>Unrelated recap content.</p></article>"
        ),
    )

    result = await service.translate_fulltext_to_zh(entry)

    assert result == "正文翻译"
    user_prompt = mock_call.call_args.args[1]
    assert "Requested article body." in user_prompt
    assert "AI Twitter Recap" not in user_prompt
    assert "Unrelated recap content." not in user_prompt


@pytest.mark.asyncio
async def test_article_language_service_summarize(monkeypatch):
    """Verify that summarize falls back to title if API call fails or is mocked."""
    config = DigestConfig(
        llm_api_key="fake-key",
        llm_base_url="https://api.deepseek.com",
        llm_model="deepseek-v4-flash"
    )
    service = ArticleLanguageService(config)

    # Mock LLM API call
    mock_call = AsyncMock(return_value="这是测试摘要内容，长度足够长以满足摘要要求。")
    monkeypatch.setattr(service, "_call_llm", mock_call)

    entry = Entry(
        title="Test Title",
        summary="<p>Some test summary content to be summarized.</p>",
        content="<p>Full content text.</p>"
    )

    summary = await service.summarize_to_zh(entry)
    assert summary == "这是测试摘要内容，长度足够长以满足摘要要求。"
    assert mock_call.called


@pytest.mark.asyncio
async def test_daily_digest_service_classification(db_session):
    """Verify categorization logic in DailyDigestService."""
    # 1. Create a user
    user = User(
        email="digest.test@example.com",
        name="Digest User",
        is_active=True,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    # 2. Create folders: Root Folder "AI" and Child Folder "Study"
    root_folder = Folder(
        name="AI",
        type="feed",
        user_id=user.id,
        parent_id=None,
    )
    db_session.add(root_folder)
    await db_session.commit()
    await db_session.refresh(root_folder)

    child_folder = Folder(
        name="Study",
        type="feed",
        user_id=user.id,
        parent_id=root_folder.id,
    )
    db_session.add(child_folder)
    await db_session.commit()
    await db_session.refresh(child_folder)

    # 3. Create feeds and subscriptions
    feed1 = Feed(url="https://feed1.example.com", title="AI News")
    feed2 = Feed(url="https://feed2.example.com", title="Study Guide")
    feed3 = Feed(url="https://feed3.example.com", title="Unclassified News")
    db_session.add_all([feed1, feed2, feed3])
    await db_session.commit()
    await db_session.refresh(feed1)
    await db_session.refresh(feed2)
    await db_session.refresh(feed3)

    # Sub1 in root_folder, Sub2 in child_folder, Sub3 unclassified
    sub1 = Subscription(user_id=user.id, feed_id=feed1.id, folder_id=root_folder.id)
    sub2 = Subscription(user_id=user.id, feed_id=feed2.id, folder_id=child_folder.id)
    sub3 = Subscription(user_id=user.id, feed_id=feed3.id, folder_id=None)
    db_session.add_all([sub1, sub2, sub3])
    await db_session.commit()

    # 4. Invoke classification
    digest_service = DailyDigestService(db_session)
    categories = await digest_service.load_top_level_feed_categories(user.id)

    # Expect:
    # "AI" category has feeds [feed1.id, feed2.id]
    # "Unclassified" category has feeds [feed3.id]
    assert "AI" in categories
    assert feed1.id in categories["AI"]
    assert feed2.id in categories["AI"]

    assert "Unclassified" in categories
    assert feed3.id in categories["Unclassified"]


def test_normalize_digest_url():
    url1 = "https://www.bbc.co.uk/news/articles/cqn4e2py48kwo?at_medium=RSS&at_campaign=rss"
    url2 = "https://www.bbc.co.uk/news/articles/cqn4e2py48kwo#0"
    url3 = "https://www.bbc.co.uk/news/articles/cqn4e2py48kwo#1"
    url4 = "https://www.bbc.co.uk/news/articles/cqn4e2py48kwo/?utm_source=twitter&utm_medium=social"

    n1 = normalize_digest_url(url1)
    n2 = normalize_digest_url(url2)
    n3 = normalize_digest_url(url3)
    n4 = normalize_digest_url(url4)

    assert n1 == "https://www.bbc.co.uk/news/articles/cqn4e2py48kwo"
    assert n1 == n2 == n3 == n4


def test_is_similar_story_dedup():
    t1 = "Iran targets US military base in Bahrain with drone attack"
    t2 = "Iran targets US military base in Bahrain with drone attack - BBC News"
    assert is_similar_story(t1, t2) is True

    zh1 = "伊朗对美国驻巴林军事基地发动无人机袭击"
    zh2 = "伊朗对美军驻巴林军事基地发动无人机袭击"
    assert is_similar_story(zh1, zh2) is True

    summit1 = "Trump, Putin and Xi plan historic joint meeting in China next week, White House says"
    summit2 = "White House says Trump, Putin and Xi plan historic summit in China"
    assert is_similar_story(summit1, summit2) is True

    unrelated = "SpaceX launches new satellite constellation"
    assert is_similar_story(t1, unrelated) is False

