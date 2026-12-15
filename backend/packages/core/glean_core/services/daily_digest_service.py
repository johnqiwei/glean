"""
Daily Digest Service.

Orchestrates candidate retrieval, real-time preference scoring,
summarization, database recording, and dispatching to Feishu.
"""

import re
import urllib.parse
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from glean_core import get_logger
from glean_core.schemas.config import DigestConfig, FeishuConfig
from glean_core.services.article_language_service import ArticleLanguageService
from glean_core.services.feishu_bot_client import FeishuBotClient
from glean_core.services.typed_config_service import TypedConfigService
from glean_database.models import (
    DigestItem,
    DigestRun,
    Entry,
    Feed,
    Folder,
    Subscription,
    UserEntry,
)

logger = get_logger(__name__)


def normalize_digest_url(url: str) -> str:
    """Normalize article URL by stripping tracking queries and fragments."""
    if not url:
        return ""
    parsed = urllib.parse.urlsplit(url.strip())
    clean_query = ""
    if parsed.query:
        params = [
            p for p in parsed.query.split("&")
            if not p.lower().startswith("utm_")
            and not p.lower().startswith("at_")
            and not p.lower().startswith("oc=")
        ]
        clean_query = "&".join(params)
    return parsed._replace(query=clean_query, fragment="").geturl().rstrip("/")


def normalize_digest_title(title: str) -> str:
    """Clean and normalize title for similarity comparison."""
    cleaned = (title or "").lower()
    cleaned = re.sub(r"\s+-\s+.*$", "", cleaned)
    cleaned = re.sub(r"\s*\|.*$", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def is_similar_story(t1: str, t2: str, threshold: float = 0.50) -> bool:
    """Check if two titles represent the same news story."""
    c1 = normalize_digest_title(t1)
    c2 = normalize_digest_title(t2)
    if not c1 or not c2:
        return False
    if c1 == c2:
        return True

    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", c1) or re.search(r"[\u4e00-\u9fff]", c2))
    if has_cjk:
        ng1 = {c1.replace(" ", "")[i : i + 2] for i in range(max(len(c1.replace(" ", "")) - 1, 1))}
        ng2 = {c2.replace(" ", "")[i : i + 2] for i in range(max(len(c2.replace(" ", "")) - 1, 1))}
        if not ng1 or not ng2:
            return False
        return (len(ng1 & ng2) / max(min(len(ng1), len(ng2)), 1)) >= threshold

    s1 = set(c1.split())
    s2 = set(c2.split())
    if not s1 or not s2:
        return False
    inter = s1 & s2
    if not inter:
        return False
    overlap = len(inter) / max(min(len(s1), len(s2)), 1)
    return overlap >= threshold


class DailyDigestService:
    """
    Orchestrates daily news digests.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.db = session
        self.config_service = TypedConfigService(session)

    async def _get_folder_tree_ids(self, folder_id: str, user_id: str) -> list[str]:
        """
        Recursively get all child folder IDs including the parent folder itself.
        """
        result_ids = [folder_id]

        async def get_children(parent_id: str) -> list[str]:
            stmt = select(Folder.id).where(
                Folder.parent_id == parent_id,
                Folder.user_id == user_id,
                Folder.type == "feed",
            )
            result = await self.db.execute(stmt)
            child_ids = [str(row[0]) for row in result.all()]

            all_ids = child_ids.copy()
            for child_id in child_ids:
                all_ids.extend(await get_children(child_id))
            return all_ids

        result_ids.extend(await get_children(folder_id))
        return result_ids

    async def load_top_level_feed_categories(self, user_id: str) -> dict[str, list[str]]:
        """
        Maps top-level category folder names to their descendant feed IDs.
        Unclassified subscriptions are mapped to "Unclassified".
        """
        # Find root folders
        stmt = select(Folder).where(
            Folder.user_id == user_id,
            Folder.parent_id.is_(None),
            Folder.type == "feed",
        )
        result = await self.db.execute(stmt)
        root_folders = result.scalars().all()

        category_to_feeds: dict[str, list[str]] = {}

        # 1. Folder-grouped subscriptions
        for folder in root_folders:
            folder_ids = await self._get_folder_tree_ids(folder.id, user_id)
            sub_stmt = select(Subscription.feed_id).where(
                Subscription.user_id == user_id,
                Subscription.folder_id.in_(folder_ids),
            )
            sub_res = await self.db.execute(sub_stmt)
            feed_ids = [str(row[0]) for row in sub_res.all()]
            if feed_ids:
                category_to_feeds[folder.name] = feed_ids

        # 2. Unclassified subscriptions
        unclass_stmt = select(Subscription.feed_id).where(
            Subscription.user_id == user_id,
            Subscription.folder_id.is_(None),
        )
        unclass_res = await self.db.execute(unclass_stmt)
        unclass_feed_ids = [str(row[0]) for row in unclass_res.all()]
        if unclass_feed_ids:
            category_to_feeds["Unclassified"] = unclass_feed_ids

        return category_to_feeds

    async def generate_digest_for_user(
        self,
        user_id: str,
        score_service: Any,
    ) -> DigestRun | None:
        """
        Generate and send a daily digest for a specific user.
        """
        # Load configs
        digest_config = await self.config_service.get(DigestConfig)
        feishu_config = await self.config_service.get(FeishuConfig)

        if not digest_config.enabled or not feishu_config.enabled:
            logger.info(
                "Digest or Feishu config is disabled",
                extra={"digest_enabled": digest_config.enabled, "feishu_enabled": feishu_config.enabled},
            )
            return None

        chat_id = feishu_config.news_chat_id
        if not chat_id:
            logger.error("Feishu news_chat_id is not configured, aborting digest run")
            return None

        # Determine time window
        now = datetime.now(UTC)
        window_start = now - timedelta(hours=digest_config.lookback_hours)
        window_end = now

        # Create DigestRun
        run = DigestRun(
            user_id=user_id,
            window_start=window_start,
            window_end=window_end,
            status="processing",
            target_channel="feishu",
            feishu_chat_id=chat_id,
        )
        self.db.add(run)
        await self.db.commit()
        await self.db.refresh(run)

        try:
            # Load categories & feeds mapping
            category_to_feeds = await self.load_top_level_feed_categories(user_id)
            if not category_to_feeds:
                logger.info("No subscribed feeds found for user", extra={"user_id": user_id})
                run.status = "sent"
                await self.db.commit()
                return run

            # Subquery to exclude previously sent entries within the lookback window
            lookback_limit = now - timedelta(days=digest_config.duplicate_lookback_days)
            sent_subq = select(DigestItem.entry_id).where(
                DigestItem.user_id == user_id,
                DigestItem.created_at >= lookback_limit,
            )

            # Query previously sent entries to exclude by normalized URL
            sent_urls_stmt = (
                select(Entry.url)
                .join(DigestItem, DigestItem.entry_id == Entry.id)
                .where(
                    DigestItem.user_id == user_id,
                    DigestItem.created_at >= lookback_limit,
                )
            )
            sent_urls_res = await self.db.execute(sent_urls_stmt)
            sent_urls: set[str] = {
                normalize_digest_url(row[0]) for row in sent_urls_res.all() if row[0]
            }

            # Helper objects
            lang_service = ArticleLanguageService(digest_config)
            feishu_client = FeishuBotClient(feishu_config)

            sent_items_to_save: list[DigestItem] = []
            dispatch_failures = 0
            code_counter = 1

            # Track URLs and titles selected across all categories in this digest run
            seen_urls_in_run: set[str] = set()
            seen_titles_in_run: list[str] = []

            for category_name, feed_ids in category_to_feeds.items():
                logger.info(
                    "Processing candidates for category",
                    extra={"category": category_name, "feeds_count": len(feed_ids)},
                )

                # Fetch entry candidates
                stmt = select(Entry, Feed.title.label("feed_title")).join(Feed, Entry.feed_id == Feed.id).outerjoin(
                    UserEntry,
                    (Entry.id == UserEntry.entry_id) & (UserEntry.user_id == user_id),
                ).where(
                    Entry.feed_id.in_(feed_ids),
                    ~Entry.id.in_(sent_subq),
                )

                # Filter by publication window
                published_col = func.coalesce(Entry.published_at, Entry.created_at)
                stmt = stmt.where(published_col >= window_start, published_col < window_end)

                # Filter out read entries
                if digest_config.exclude_read_entries:
                    stmt = stmt.where((UserEntry.is_read.is_(False)) | (UserEntry.is_read.is_(None)))

                # Keep recent unembedded articles eligible during an outage.
                # ScoreService uses its neutral score for missing vectors.
                stmt = stmt.order_by(published_col.desc()).limit(digest_config.candidate_limit_per_category)

                res = await self.db.execute(stmt)
                rows = res.all()
                if not rows:
                    continue

                entries = [row[0] for row in rows]
                feed_title_map = {str(row[0].id): str(row[1]) for row in rows}

                # Score candidates in batch
                scores: dict[str, float] = {}
                if score_service:
                    try:
                        scores_result = await score_service.batch_calculate_scores(user_id, entries)
                        for entry_id, score_val in scores_result.items():
                            if isinstance(score_val, dict):
                                scores[entry_id] = float(score_val.get("score", 50.0))
                            else:
                                scores[entry_id] = float(score_val)
                    except Exception as score_err:
                        logger.error("Batch scoring failed, using default fallback score", extra={"error": str(score_err)})
                        scores = {entry.id: 50.0 for entry in entries}
                else:
                    scores = {entry.id: 50.0 for entry in entries}

                # Sort candidates by preference score descending, then published_at descending
                scored_entries = []
                for entry in entries:
                    score = scores.get(entry.id, 50.0)
                    if digest_config.min_score is None or score >= digest_config.min_score:
                        scored_entries.append((entry, score))

                def _sort_key(item: tuple[Entry, float]) -> tuple[float, Any]:
                    return (item[1], item[0].published_at or item[0].created_at)

                scored_entries.sort(key=_sort_key, reverse=True)

                # Pick top N non-duplicate candidates
                selected: list[tuple[Entry, float]] = []
                for entry, score in scored_entries:
                    if len(selected) >= digest_config.top_per_category:
                        break

                    norm_url = normalize_digest_url(entry.url)
                    if norm_url:
                        if norm_url in sent_urls:
                            logger.info(
                                "Skipping candidate already sent in recent digest window",
                                extra={"entry_id": entry.id, "url": entry.url, "title": entry.title},
                            )
                            continue
                        if norm_url in seen_urls_in_run:
                            logger.info(
                                "Skipping candidate with duplicate URL in this digest run",
                                extra={"entry_id": entry.id, "url": entry.url, "title": entry.title},
                            )
                            continue

                    if any(is_similar_story(entry.title, past_title) for past_title in seen_titles_in_run):
                        logger.info(
                            "Skipping candidate with duplicate story/title in this digest run",
                            extra={"entry_id": entry.id, "title": entry.title},
                        )
                        continue

                    selected.append((entry, score))
                    if norm_url:
                        seen_urls_in_run.add(norm_url)
                    seen_titles_in_run.append(entry.title)

                if not selected:
                    continue

                # Process summaries, translations and prepare DigestItems
                category_items: list[DigestItem] = []
                for rank, (entry, score) in enumerate(selected, start=1):
                    code = f"n{code_counter:02d}"
                    code_counter += 1

                    # Generate Chinese title and summary
                    logger.info("Summarizing article", extra={"entry_id": entry.id, "code": code})
                    summary_zh = await lang_service.summarize_to_zh(entry)

                    # We also translate the title using DeepSeek for a fully Chinese report
                    title_zh = entry.title
                    try:
                        translated_title = await lang_service.translate_title(entry.title)
                        if translated_title:
                            title_zh = translated_title
                    except Exception:
                        logger.warning("Title translation failed, using original", extra={"entry_id": entry.id})

                    # Find folder ID if any
                    sub_stmt = select(Subscription.folder_id).where(
                        Subscription.user_id == user_id,
                        Subscription.feed_id == entry.feed_id,
                    )
                    sub_res = await self.db.execute(sub_stmt)
                    folder_id = sub_res.scalar_one_or_none()

                    item = DigestItem(
                        run_id=run.id,
                        user_id=user_id,
                        folder_id=folder_id,
                        category_name=category_name,
                        entry_id=entry.id,
                        code=code,
                        rank=rank,
                        score=score,
                        title_zh=title_zh,
                        summary_zh=summary_zh,
                    )
                    category_items.append(item)

                # Send category message to Feishu (one Feishu message per category)
                if category_items:
                    # Construct Feishu post elements
                    post_content: list[list[dict[str, Any]]] = []

                    for item in category_items:
                        # Find original entry object to link it
                        orig_entry = next(entry for entry, _ in selected if entry.id == item.entry_id)
                        feed_title = feed_title_map.get(item.entry_id, "RSS Feed")
                        pub_time_str = ""
                        if orig_entry.published_at:
                            pub_time_str = orig_entry.published_at.strftime("%H:%M")
                        else:
                            pub_time_str = orig_entry.created_at.strftime("%H:%M")

                        post_content.append([
                            {"tag": "text", "text": f"{item.code}  "},
                            {"tag": "a", "text": item.title_zh, "href": orig_entry.url},
                        ])
                        post_content.append([
                            {"tag": "text", "text": f"评分：{item.score}  |  来源：{feed_title}  |  发布时间：{pub_time_str}"}
                        ])
                        post_content.append([
                            {"tag": "text", "text": f"摘要：{item.summary_zh}"}
                        ])
                        post_content.append([
                            {"tag": "text", "text": "回复 "},
                            {"tag": "text", "text": f"@{feishu_config.app_id or 'Glean'} {item.code}", "style": ["bold"]},
                            {"tag": "text", "text": " 获取中文原文\n\n"}
                        ])

                    # Dispatch to Feishu
                    title_text = f"【Glean Daily • {category_name} • {now.strftime('%Y-%m-%d')}】"
                    try:
                        feishu_msg_id = await feishu_client.send_rich_text_message(
                            chat_id=chat_id,
                            title=title_text,
                            content=post_content,
                        )
                        for item in category_items:
                            item.feishu_message_id = feishu_msg_id
                        self.db.add_all(category_items)
                        await self.db.commit()
                        sent_items_to_save.extend(category_items)
                    except Exception as dispatch_err:
                        dispatch_failures += 1
                        logger.error(
                            "Failed to dispatch Feishu message for category",
                            extra={"category": category_name, "error": str(dispatch_err)},
                        )

            # Update final run status
            if sent_items_to_save:
                run.status = "partial_failed" if dispatch_failures else "sent"
            else:
                run.status = "failed" if dispatch_failures else "sent"
                if dispatch_failures:
                    run.error_message = "All Feishu dispatch attempts failed"
                else:
                    logger.info("No items qualified for this digest run")

            await self.db.commit()
            return run

        except Exception as run_err:
            logger.exception("Digest run failed", extra={"run_id": run.id})
            run.status = "failed"
            run.error_message = str(run_err)
            await self.db.commit()
            return run
