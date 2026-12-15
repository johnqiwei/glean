"""Read-only ingestion and delivery checks for the worker log and Redis."""

import json
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import func, select

from glean_core import get_logger
from glean_core.schemas.config import DigestConfig
from glean_core.services import TypedConfigService
from glean_database.models import DigestItem, DigestRun, Entry, Feed, FeedStatus
from glean_database.session import get_session_context

logger = get_logger(__name__)


async def check_ingestion(ctx: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(UTC)
    async with get_session_context() as session:
        feeds = (
            await session.execute(
                select(
                    Feed.last_fetched_at, Feed.error_count, Feed.status, Feed.subscriptions.any()
                )
            )
        ).all()
        subscribed = [row for row in feeds if row[3]]
        fresh = sum(
            bool(
                last
                and last >= now - timedelta(hours=1)
                and not errors
                and status == FeedStatus.ACTIVE
            )
            for last, errors, status, _ in subscribed
        )
        total, done, stale, failed = (
            await session.execute(
                select(
                    func.count(),
                    func.count().filter(Entry.embedding_status == "done"),
                    func.count().filter(
                        Entry.embedding_status.in_(["pending", "processing"]),
                        Entry.created_at < now - timedelta(minutes=30),
                    ),
                    func.count().filter(Entry.embedding_status == "failed"),
                )
                .select_from(Entry)
                .join(Feed)
                .where(Feed.subscriptions.any())
            )
        ).one()
        config = await TypedConfigService(session).get(DigestConfig)
        missing = 0
        if config.enabled and config.user_ids:
            local = now.astimezone(ZoneInfo(config.timezone))
            due = local.replace(hour=config.daily_hour, minute=0, second=0, microsecond=0)
            if local < due + timedelta(minutes=45):
                due -= timedelta(days=1)
            delivered = (
                await session.scalars(
                    select(DigestRun.user_id)
                    .join(DigestItem, DigestItem.run_id == DigestRun.id)
                    .where(
                        DigestRun.created_at >= due,
                        DigestRun.created_at < due + timedelta(days=1),
                        DigestRun.status == "sent",
                        DigestItem.feishu_message_id.is_not(None),
                    )
                )
            ).all()
            missing = len(set(config.user_ids) - set(delivered))
        report = {
            "checked_at": now.isoformat(),
            "subscribed": len(subscribed),
            "inactive_sources": len(feeds) - len(subscribed),
            "fresh_success": fresh,
            "fresh_success_pct": round(100 * fresh / len(subscribed), 2) if subscribed else None,
            "articles": total,
            "done": done,
            "coverage_pct": round(100 * done / total, 2) if total else None,
            "overdue": stale,
            "failed": failed,
            "unconfirmed_digests": missing,
        }
    log = logger.warning if missing or stale or failed or fresh < len(subscribed) else logger.info
    log(f"Glean ingestion health: {report}")
    await ctx["redis"].set("glean:health:ingestion", json.dumps(report), ex=3600)
    return report
