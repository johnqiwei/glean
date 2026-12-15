"""Event grouping and source-aware ranking shared by live digests and replay."""

import re
import urllib.parse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

from glean_database.models import Entry


def normalize_digest_url(url: str) -> str:
    """Normalize article URL by stripping tracking queries and fragments."""
    if not url:
        return ""
    parsed = urllib.parse.urlsplit(url.strip())
    clean_query = ""
    if parsed.query:
        params = [
            p
            for p in parsed.query.split("&")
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

    # A model or release number can be the only difference between two launches.
    numbers = [set(re.findall(r"\d+(?:\.\d+)*", t)) for t in (t1, t2)]
    if numbers[0] and numbers[1] and numbers[0] != numbers[1]:
        return False

    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", c1) or re.search(r"[\u4e00-\u9fff]", c2))
    if has_cjk:
        ng1 = {c1.replace(" ", "")[i : i + 2] for i in range(max(len(c1.replace(" ", "")) - 1, 1))}
        ng2 = {c2.replace(" ", "")[i : i + 2] for i in range(max(len(c2.replace(" ", "")) - 1, 1))}
        if min(len(ng1), len(ng2)) < 3:
            return False
        return (len(ng1 & ng2) / max(min(len(ng1), len(ng2)), 1)) >= threshold

    s1 = set(c1.split())
    s2 = set(c2.split())
    if min(len(s1), len(s2)) < 3:
        return False
    inter = s1 & s2
    if not inter:
        return False
    # Reworded headlines may still share several named actors and an event.
    # Require a fourth substantive term, not just common linking words.
    names = [
        {word.lower() for word in re.findall(r"\b[A-Z][A-Za-z0-9]{2,}\b", title)}
        for title in (t1, t2)
    ]
    if (
        len(names[0] & names[1]) >= 3
        and len(
            {w for w in inter if len(w) >= 3}
            - {
                "and",
                "the",
                "for",
                "from",
                "with",
                "after",
                "over",
                "says",
                "new",
                "its",
            }
        )
        >= 4
    ):
        return True
    overlap = len(inter) / max(min(len(s1), len(s2)), 1)
    return overlap >= threshold


# Prefer first-party releases for the domains the reader subscribes to.
PRIMARY_DOMAINS = (
    "openai.com",
    "anthropic.com",
    "huggingface.co",
    "deepmind.google",
    "research.google",
    "research.googleblog.com",
    "berkeley.edu",
    "cmu.edu",
    "federalreserve.gov",
    "ecb.europa.eu",
    "stats.gov.cn",
    "pbc.gov.cn",
)


def primary_source(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in PRIMARY_DOMAINS)


@dataclass
class Pick:
    entry: Entry
    score: float
    related: list[Entry]


def _overlap(a: str, b: str) -> float:
    def tokens(title: str) -> set[str]:
        value = normalize_digest_title(title)
        if re.search(r"[\u4e00-\u9fff]", value):
            value = value.replace(" ", "")
            return {value[i : i + 2] for i in range(len(value) - 1)}
        return set(value.split()) - {"to", "a", "of", "the", "on", "in", "for", "and"}

    x, y = tokens(a), tokens(b)
    return len(x & y) / max(1, len(x | y))


def rank_events(
    entries: list[Entry],
    scores: dict[str, float],
    now: datetime,
    limit: int,
    history: list[str],
    exposure: Counter[str],
    groups: list[list[int]],
    importance: dict[int, int],
    prior: list[str],
    explore: bool = False,
) -> list[Pick]:
    """Indices in the editorial analysis refer to entries followed by prior titles."""
    if limit <= 0:
        return []
    clusters: list[list[int]] = []
    claimed: set[int] = set()
    for group in groups:
        claimed.update(group)
        # A different category already covers this event.
        if all(
            i < len(entries) and not any(is_similar_story(entries[i].title, t, 0.75) for t in prior)
            for i in group
        ):
            clusters.append(group.copy())
    for i, entry in enumerate(entries):
        if i in claimed or any(is_similar_story(entry.title, t, 0.75) for t in prior):
            continue
        for cluster in clusters:
            if is_similar_story(entry.title, entries[cluster[0]].title, 0.75):
                cluster.append(i)
                break
        else:
            clusters.append([i])

    # Compute static signals once. Prefer the firsthand report of a shared event.
    base: dict[int, float] = {}
    impact_by_entry: dict[int, int] = {}
    for cluster in clusters:
        sources = len({entries[i].feed_id for i in cluster})
        impact = max(importance.get(i, 50) for i in cluster)
        impact = min(100, impact + 10 * min(2, sources - 1))
        for i in cluster:
            impact_by_entry[i] = impact
            e = entries[i]
            age = max(0, (now - (e.published_at or e.created_at)).total_seconds() / 3600)
            freshness = max(0, 100 - age * 100 / 24)
            novelty = 100 * (1 - max((_overlap(e.title, t) for t in history), default=0))
            origin = 100 if primary_source(e.url) else 60
            base[i] = (
                0.30 * scores.get(e.id, 50)
                + 0.25 * impact
                + 0.15 * origin
                + 0.10 * freshness
                + 0.10 * novelty
            )

    selected: list[Pick] = []
    used: Counter[str] = Counter()
    # For the production top three, a source can occupy at most two slots.
    cap = max(1, (2 * limit + 2) // 3)
    while clusters and len(selected) < limit:
        choices = []
        for c, cluster in enumerate(clusters):
            for i in cluster:
                e = entries[i]
                if used[e.feed_id] >= cap:
                    continue
                score = base[i] + (10 if not used[e.feed_id] else 0)
                # Do not fill the last slot with low-impact material just for variety.
                if impact_by_entry[i] < 50 and score < 55:
                    continue
                choices.append((score, i, c))
        if not choices:
            break
        best = max(s for s, _, _ in choices)
        # A small exploration budget never promotes a substantially weaker story.
        if explore and len(selected) == limit - 1:
            pool = [x for x in choices if x[0] >= best - 4 and not used[entries[x[1]].feed_id]]
            if pool:
                least = min(exposure[entries[i].feed_id] for _, i, _ in pool)
                choices = [x for x in pool if exposure[entries[x[1]].feed_id] == least]
        score, i, c = max(choices, key=lambda x: (x[0], -x[1]))
        entry = entries[i]
        used[entry.feed_id] += 1
        related = []
        linked = {entry.feed_id}
        for j in sorted(clusters.pop(c), key=base.__getitem__, reverse=True):
            other = entries[j]
            if other.feed_id not in linked and len(related) < 2:
                related.append(other)
                linked.add(other.feed_id)
        selected.append(Pick(entry, round(score, 1), related))
    return selected
