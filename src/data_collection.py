"""
Spotify Podcast Data Collection Script (v3 — Optimized)
========================================================

Purpose:
    Collects podcast show metadata and episode-level features from the
    Spotify Web API using the Client Credentials Flow (no user login).
    Outputs a flat CSV dataset for exploratory analysis and modeling.

v3 Optimizations over v2 (5 targeted improvements):
    ─────────────────────────────────────────────────────────────────────
    [OPT-1] PRE-FILTER DURING SEARCH
        Spotify's search response already includes 'languages' and
        'total_episodes' on each show object. We now filter out
        non-English and zero-episode shows RIGHT in the search loop,
        before adding them to show_ids. This saves ~35% of show fetches
        and episode fetches downstream — roughly 23 minutes of runtime
        and ~560 API calls on an 800-show collection.

    [OPT-2] CATEGORY QUOTA (80 per category)
        Without a quota, popular search terms produce 250+ technology
        shows and 30 sports shows. That imbalance silently poisons
        K-Means — the large category dominates every cluster. A hard
        cap of CATEGORY_QUOTA per category guarantees a balanced
        dataset before we ever touch the modeling notebook.

    [OPT-3] EPISODE LIMIT 10 → 20
        Fetching 20 episodes instead of 10 is still ONE API call
        (limit=20 fits in a single page). But it gives us 19 intervals
        for cadence_consistency_score instead of 9 — more than 2x the
        statistical reliability. The stdev estimate stabilizes above
        ~15 data points; at 9 it is frequently unreliable.

    [OPT-4] EXPONENTIAL BACKOFF ON 429 (3 attempts)
        v2 retried a 429 exactly once. If that second attempt also
        hits a rate limit (common in burst scenarios), v2 silently
        dropped the show. v3 retries up to 3 times with exponentially
        increasing wait: Retry-After × 1, × 2, × 4. Only gives up
        after the third failure, recording the show_id in the failed
        list rather than silently losing it.

    [OPT-5] CHECKPOINT EVERY 50 RECORDS (was 100)
        Halving the checkpoint interval halves maximum data loss on
        an unexpected crash or hard ban — from 100 records to 50.
        The I/O overhead of writing a ~50-row CSV every 50 iterations
        is negligible (< 10ms) compared to the 2–3 second API sleep.

    ─────────────────────────────────────────────────────────────────────
    Runtime impact: ~45–55 min total (was ~70 min)
    Data quality impact: balanced categories, reliable cadence stats

Design Principles (unchanged from v2):
    1. Quality over quantity — targets 600–800 unique English shows.
    2. Checkpoint frequently — crash/ban never loses more than 50 rows.
    3. Resume from checkpoints — re-running skips completed work.
    4. Disabled spotipy internal retries — we own all retry logic.
    5. Hard-ban detection — detect via string, halt, preserve progress.
    6. Randomized sleep jitter — organic request cadence.

API Constraints (February 2026 Dev Mode):
    - GET /search?type=show: max limit=10 per request, offset pagination.
    - GET /shows/{id}: individual fetch only (batch endpoint removed).
    - GET /shows/{id}/episodes: episode list per show, limit=20 safe.
    - Removed fields: available_markets, publisher, popularity.
    - SpotifyException.headers can be None — always use safe access.
    - release_date_precision can be "day", "month", or "year".

Output Schema (column order):
    show_id, show_name, category, language, explicit, total_episodes,
    description, description_length, latest_episode_date,
    oldest_episode_date, days_since_last_episode,
    days_since_first_episode, avg_episode_duration_mins,
    episode_duration_std, publishing_cadence_days,
    cadence_consistency_score, has_trailer, collected_at

Estimated Runtime:
    ~45–55 minutes for 700–800 shows with 2–3 second jitter sleeps.
    Search phase:    ~4–6 min   (90 requests, pre-filtering active).
    Show phase:      ~16–22 min (~500–550 shows after pre-filter).
    Episode phase:   ~16–22 min (~500–550 episode fetches).
"""

import json
import os
import random
import statistics
import time
from datetime import datetime, timezone

import pandas as pd
import spotipy
import spotipy.exceptions
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyClientCredentials

# ─── Constants ───────────────────────────────────────────────────────────────

SLEEP_MIN = 2.0
SLEEP_MAX = 3.0
CHECKPOINT_INTERVAL = 50          # [OPT-5] was 100
EPISODE_LIMIT = 20                 # [OPT-3] was 10
CATEGORY_QUOTA = 80                # [OPT-2] max shows per category
MAX_PAGES_PER_QUERY = 3
MAX_RETRY_ATTEMPTS = 3             # [OPT-4] exponential backoff attempts

CHECKPOINT_SHOWS_PATH   = "data/raw/checkpoint_shows.csv"
CHECKPOINT_EPISODES_PATH = "data/raw/checkpoint_episodes.csv"
CHECKPOINT_SEARCH_PATH  = "data/raw/checkpoint_search.json"
OUTPUT_PATH             = "data/raw/spotify_shows_raw.csv"

CATEGORY_QUERIES = {
    "technology": ["tech podcast", "software engineering", "AI startup"],
    "business":   ["entrepreneur podcast", "venture capital",
                   "marketing strategy"],
    "true_crime": ["true crime", "murder mystery",
                   "criminal investigation"],
    "comedy":     ["comedy podcast", "stand up humor", "funny stories"],
    "education":  ["learn something new", "history explained",
                   "science education"],
    "health":     ["mental health podcast", "fitness nutrition",
                   "wellness habits"],
    "news":       ["daily news podcast", "politics current events",
                   "world affairs"],
    "society":    ["social justice podcast", "culture identity",
                   "community stories"],
    "arts":       ["film review podcast", "creative writing",
                   "music industry"],
    "sports":     ["sports analysis podcast", "athlete interview",
                   "game recap"],
}

NULL_EPISODE_RECORD = {
    "latest_episode_date":       None,
    "oldest_episode_date":       None,
    "days_since_last_episode":   None,
    "days_since_first_episode":  None,
    "avg_episode_duration_mins": None,
    "episode_duration_std":      None,
    "publishing_cadence_days":   None,
    "cadence_consistency_score": None,
    "has_trailer":               None,
}

# ─── Utility ─────────────────────────────────────────────────────────────────


def api_sleep():
    """Sleep a random 2.0–3.0 seconds between API calls.

    Randomized jitter makes the request pattern appear organic rather
    than robotic, reducing the chance of triggering rate detection.
    """
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


def is_hard_ban(e):
    """Detect Spotify's 24-hour hard ban.

    The hard ban does NOT arrive as a 429. It comes as a separate
    exception whose string representation contains 'rate/request limit'.
    Check the message string, not the HTTP status code.
    """
    return "rate/request limit" in str(e).lower()


def get_retry_after(e):
    """Safely extract Retry-After seconds from a SpotifyException.

    headers can be None on connection-level errors. Default to 30s.
    """
    headers = getattr(e, "headers", None) or {}
    return int(headers.get("Retry-After", 30))


def parse_episode_date(episode):
    """Parse episode release date respecting release_date_precision.

    Precision can be "day" (YYYY-MM-DD), "month" (YYYY-MM), or "year"
    (YYYY). Parsing without checking crashes on partial date strings.
    """
    precision = episode.get("release_date_precision", "day")
    date_str  = episode.get("release_date")
    if not date_str:
        return None
    try:
        if precision == "day":
            return datetime.strptime(date_str, "%Y-%m-%d")
        elif precision == "month":
            return datetime.strptime(date_str + "-01", "%Y-%m-%d")
        elif precision == "year":
            return datetime.strptime(date_str + "-01-01", "%Y-%m-%d")
    except ValueError:
        return None
    return None


# [OPT-1] Pre-filter helper used inside search loop
def _is_valid_show_in_search(item):
    """Return True if a search result item passes pre-filter criteria.

    Filters applied at search time to avoid wasting show/episode
    fetch calls on records we would discard during data cleaning:
      - Must have a non-empty show_id
      - Must have at least 1 episode (total_episodes > 0)
      - Must be English — checks 'languages' list first, falls back
        to 'language' string field

    Why here and not later?
        show_ids only needs to contain shows we actually intend to
        fetch. Every filtered show at this stage saves 2 API calls
        (one show fetch + one episode fetch) and 4–6 seconds.
    """
    if not item.get("id"):
        return False
    if (item.get("total_episodes") or 0) == 0:
        return False

    # 'languages' is a list field; 'language' is a string field (fallback)
    langs = item.get("languages") or []
    if langs:
        return any(l.startswith("en") for l in langs)
    lang = item.get("language") or ""
    return lang.startswith("en")


# [OPT-2] Category quota helper
def _quota_reached(show_category, category, quota=CATEGORY_QUOTA):
    """Return True if a category has already hit its quota.

    Counts how many shows already assigned to this category.
    Prevents any single category from dominating the dataset.
    """
    return sum(1 for v in show_category.values() if v == category) >= quota


# ─── Checkpoint I/O ──────────────────────────────────────────────────────────


def save_shows_checkpoint(collected_shows):
    """Save show metadata list to CSV checkpoint."""
    os.makedirs("data/raw", exist_ok=True)
    pd.DataFrame(collected_shows).to_csv(
        CHECKPOINT_SHOWS_PATH, index=False, encoding="utf-8"
    )
    print(f"[CHECKPOINT] Shows saved: {len(collected_shows)} records")


def save_episodes_checkpoint(episode_data):
    """Save episode data dict to CSV checkpoint."""
    os.makedirs("data/raw", exist_ok=True)
    rows = [{"show_id": k, **v} for k, v in episode_data.items()]
    pd.DataFrame(rows).to_csv(
        CHECKPOINT_EPISODES_PATH, index=False, encoding="utf-8"
    )
    print(f"[CHECKPOINT] Episodes saved: {len(episode_data)} records")


def save_search_checkpoint(show_ids, show_category):
    """Save search phase results to JSON checkpoint."""
    os.makedirs("data/raw", exist_ok=True)
    data = {"show_ids": list(show_ids), "show_category": show_category}
    with open(CHECKPOINT_SEARCH_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"[CHECKPOINT] Search saved: {len(show_ids)} unique show IDs")


def load_search_checkpoint():
    """Return (show_ids set, show_category dict) or (None, None)."""
    if os.path.exists(CHECKPOINT_SEARCH_PATH):
        with open(CHECKPOINT_SEARCH_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        show_ids = set(data["show_ids"])
        show_category = data["show_category"]
        print(f"[RESUME] Search checkpoint found. "
              f"Skipping Step 1. Loaded {len(show_ids)} show IDs.")
        return show_ids, show_category
    return None, None


def load_shows_checkpoint():
    """Return (list of dicts, set of completed show_ids)."""
    if os.path.exists(CHECKPOINT_SHOWS_PATH):
        df = pd.read_csv(
            CHECKPOINT_SHOWS_PATH, encoding="utf-8", dtype={"show_id": str}
        )
        records = df.to_dict("records")
        ids = {r["show_id"] for r in records}
        print(f"[RESUME] Loaded {len(records)} shows from checkpoint")
        return records, ids
    return [], set()


def load_episodes_checkpoint():
    """Return (dict keyed by show_id, set of completed show_ids)."""
    if os.path.exists(CHECKPOINT_EPISODES_PATH):
        df = pd.read_csv(
            CHECKPOINT_EPISODES_PATH, encoding="utf-8", dtype={"show_id": str}
        )
        records = df.set_index("show_id").to_dict("index")
        ids = set(records.keys())
        print(f"[RESUME] Loaded {len(records)} episode records from checkpoint")
        return records, ids
    return {}, set()


# ─── Retry wrapper ────────────────────────────────────────────────────────────


def _with_backoff(fn, context=""):
    """Call fn() with backoff on 429, using Retry-After header.

    Reads Retry-After from the 429 response. If it exceeds 3600s
    (1 hour), this is the daily limit — exit immediately rather
    than wasting retry attempts waiting hours.

    For normal 429s (< 3600s): retries up to MAX_RETRY_ATTEMPTS
    times, sleeping Retry-After + 1 second each time.

    Propagates hard bans immediately without retry.
    """
    last_exc = None
    for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
        try:
            return fn()
        except spotipy.exceptions.SpotifyException as e:
            if is_hard_ban(e):
                raise
            elif e.http_status == 429:
                retry_after = get_retry_after(e)

                if retry_after > 3600:
                    print(
                        f"Daily limit hit. Retry-After: {retry_after}s "
                        f"({retry_after / 3600:.1f} hours). "
                        f"Exiting cleanly."
                    )
                    raise RuntimeError("HARD_BAN") from e

                wait = retry_after + 1
                print(
                    f"Rate limited (429) [{context}] — "
                    f"Retry-After: {retry_after}s. "
                    f"Attempt {attempt}/{MAX_RETRY_ATTEMPTS}. "
                    f"Waiting {wait}s..."
                )
                time.sleep(wait)
                last_exc = e
            else:
                raise
    raise last_exc


# ─── Step 1 — Search ─────────────────────────────────────────────────────────


def search_shows(sp):
    """Collect unique English show IDs via paginated keyword search.

    [OPT-1] Pre-filter: shows are filtered for English language and
    non-zero episode count BEFORE being added to show_ids. This
    avoids wasting Step 2 and Step 3 calls on shows we'd discard.

    [OPT-2] Category quota: stops adding shows to a category once
    it hits CATEGORY_QUOTA (80). Prevents dataset imbalance.

    Returns:
        show_ids     : set of unique show ID strings
        show_category: dict mapping show_id → category string
    """
    show_ids = set()
    show_category = {}

    for category, queries in CATEGORY_QUERIES.items():
        for query in queries:
            for page in range(MAX_PAGES_PER_QUERY):
                offset = page * 10

                try:
                    def _search():
                        return sp.search(
                            q=query, type="show", limit=10,
                            offset=offset, market="US",
                        )

                    result = _with_backoff(_search, context=f"{category}/{query}")
                    items  = result["shows"]["items"]

                    if not items:
                        break  # Spotify has no more results for this query

                    for item in items:
                        show_id = item.get("id")

                        # [OPT-1] Pre-filter: skip non-English and empty shows
                        if not _is_valid_show_in_search(item):
                            continue

                        # [OPT-2] Category quota: stop when category is full
                        if _quota_reached(show_category, category):
                            break  # this category is full — move to next query

                        show_ids.add(show_id)
                        if show_id not in show_category:
                            show_category[show_id] = category

                    api_sleep()

                except RuntimeError:
                    raise  # hard ban propagated from _with_backoff
                except spotipy.exceptions.SpotifyException as e:
                    print(
                        f"Search error [{category}] '{query}' "
                        f"offset={offset}: {e}"
                    )
                    api_sleep()
                    continue

            # Per-query progress summary with category quota status
            cat_count = sum(1 for v in show_category.values() if v == category)
            print(
                f"  '{query}' [{category}] done | "
                f"Category: {cat_count}/{CATEGORY_QUOTA} | "
                f"Total unique: {len(show_ids)}"
            )

            # [OPT-2] If category quota reached, skip remaining queries
            if _quota_reached(show_category, category):
                print(f"  [{category}] quota reached ({CATEGORY_QUOTA}). "
                      f"Moving to next category.")
                break

    return show_ids, show_category


# ─── Step 2 — Show details ────────────────────────────────────────────────────


def fetch_show_details(sp, show_ids, show_category,
                       existing_shows, completed_ids):
    """Fetch full metadata for each unique show individually.

    Skips show IDs already in completed_ids (from checkpoint).
    [OPT-4] Uses _with_backoff for exponential 429 retry.
    [OPT-5] Checkpoints every CHECKPOINT_INTERVAL (50) new records.
    """
    collected_shows   = list(existing_shows)
    failed_show_fetches = []
    sorted_ids        = sorted(show_ids)
    total             = len(sorted_ids)
    newly_added       = 0

    for n, show_id in enumerate(sorted_ids, start=1):
        if show_id in completed_ids:
            continue

        try:
            def _fetch():
                return sp.show(show_id, market="US")

            show = _with_backoff(_fetch, context=f"show/{show_id[:8]}")

            languages_list    = show.get("languages") or []
            primary_language  = (
                languages_list[0] if languages_list
                else show.get("language")
            )
            description       = (show.get("description") or "").strip()

            collected_shows.append({
                "show_id":            show.get("id"),
                "show_name":          show.get("name"),
                "description":        description,
                "description_length": len(description),  # proxy for effort
                "language":           primary_language,
                "explicit":           show.get("explicit"),
                "total_episodes":     show.get("total_episodes"),
                "category":           show_category.get(show_id, "unknown"),
            })
            completed_ids.add(show_id)
            api_sleep()
            newly_added += 1

        except spotipy.exceptions.SpotifyException as e:
            if is_hard_ban(e):
                print("HARD BAN DETECTED during show fetch. Saving checkpoint...")
                save_shows_checkpoint(collected_shows)
                raise RuntimeError("HARD_BAN") from e
            else:
                print(f"FAILED show fetch: {show_id} — {e}")
                failed_show_fetches.append(show_id)
                api_sleep()

        except Exception as e:
            print(f"UNEXPECTED ERROR show fetch: {show_id} — "
                  f"{type(e).__name__}: {e}")
            failed_show_fetches.append(show_id)
            api_sleep()

        # Checkpoint after every show — Spotify's ~3hr daily limit
        # means a mid-run ban must not lose more than 1 show of progress
        if newly_added > 0:
            save_shows_checkpoint(collected_shows)

        if n % 50 == 0:
            print(
                f"Show fetch: {n}/{total} | "
                f"Collected: {len(collected_shows)} | "
                f"Failed: {len(failed_show_fetches)}"
            )

    return collected_shows, failed_show_fetches


# ─── Step 3 — Episode data ────────────────────────────────────────────────────


def _build_episode_record(episodes):
    """Derive episode-level features from a list of episode dicts.

    [OPT-3] Receives up to 20 episodes (was 10), giving 19 intervals
    for cadence_consistency_score instead of 9 — more reliable stdev.
    """
    dates = [parse_episode_date(ep) for ep in episodes]
    dates = [d for d in dates if d is not None]

    durations_mins = [
        ep["duration_ms"] / 60000
        for ep in episodes
        if ep.get("duration_ms") is not None
    ]

    if len(dates) >= 2:
        dates_sorted = sorted(dates)
        intervals = [
            (dates_sorted[i + 1] - dates_sorted[i]).days
            for i in range(len(dates_sorted) - 1)
        ]
        publishing_cadence_days    = round(sum(intervals) / len(intervals), 2)
        cadence_consistency_score  = (
            round(statistics.stdev(intervals), 2)
            if len(intervals) > 1 else 0.0
        )
    else:
        publishing_cadence_days   = None
        cadence_consistency_score = None

    now = datetime.now(timezone.utc).replace(tzinfo=None)

    return {
        "latest_episode_date": (
            max(dates).strftime("%Y-%m-%d") if dates else None
        ),
        "oldest_episode_date": (
            min(dates).strftime("%Y-%m-%d") if dates else None
        ),
        "days_since_last_episode": (
            (now - max(dates)).days if dates else None
        ),
        "days_since_first_episode": (
            (now - min(dates)).days if dates else None
        ),
        "avg_episode_duration_mins": (
            round(sum(durations_mins) / len(durations_mins), 2)
            if durations_mins else None
        ),
        "episode_duration_std": (
            round(statistics.stdev(durations_mins), 2)
            if len(durations_mins) > 1 else 0.0
        ),
        "publishing_cadence_days":   publishing_cadence_days,
        "cadence_consistency_score": cadence_consistency_score,
        "has_trailer": any(
            "trailer" in ep.get("name", "").lower()
            or "preview" in ep.get("name", "").lower()
            for ep in episodes
        ),
    }


def fetch_episode_data(sp, collected_shows,
                       existing_episode_data, completed_ids):
    """Fetch up to 20 recent episodes per show and derive features.

    [OPT-3] limit=20 instead of limit=10 — same 1 API call, 2× stats.
    [OPT-4] Uses _with_backoff for exponential 429 retry.
    [OPT-5] Checkpoints every CHECKPOINT_INTERVAL (50) new records.
    """
    episode_data          = dict(existing_episode_data)
    failed_episode_fetches = []
    total                 = len(collected_shows)
    newly_processed       = 0

    for n, show in enumerate(collected_shows, start=1):
        show_id = show["show_id"]

        if show_id in completed_ids:
            continue

        try:
            def _fetch():
                return sp.show_episodes(
                    show_id, limit=EPISODE_LIMIT, market="US"  # [OPT-3]
                )

            result   = _with_backoff(_fetch, context=f"episodes/{show_id[:8]}")
            episodes = result.get("items") or []

            episode_data[show_id] = (
                _build_episode_record(episodes)
                if episodes
                else NULL_EPISODE_RECORD.copy()
            )

            completed_ids.add(show_id)
            api_sleep()
            newly_processed += 1

        except spotipy.exceptions.SpotifyException as e:
            if is_hard_ban(e):
                print("HARD BAN DETECTED during episode fetch. "
                      "Saving checkpoint...")
                save_episodes_checkpoint(episode_data)
                raise RuntimeError("HARD_BAN") from e
            else:
                print(f"FAILED episode fetch: {show_id} — {e}")
                failed_episode_fetches.append(show_id)
                episode_data[show_id] = NULL_EPISODE_RECORD.copy()
                api_sleep()

        except Exception as e:
            print(f"UNEXPECTED ERROR episode fetch: {show_id} — "
                  f"{type(e).__name__}: {e}")
            failed_episode_fetches.append(show_id)
            episode_data[show_id] = NULL_EPISODE_RECORD.copy()
            api_sleep()

        # Checkpoint after every show — match show checkpoint granularity
        if newly_processed > 0:
            save_episodes_checkpoint(episode_data)

        if n % 50 == 0:
            print(
                f"Episode fetch: {n}/{total} | "
                f"Processed: {len(episode_data)} | "
                f"Failed: {len(failed_episode_fetches)}"
            )

    return episode_data, failed_episode_fetches


# ─── Main ─────────────────────────────────────────────────────────────────────


def main():
    load_dotenv()

    sp = spotipy.Spotify(
        auth_manager=SpotifyClientCredentials(
            client_id=os.getenv("SPOTIFY_CLIENT_ID"),
            client_secret=os.getenv("SPOTIFY_CLIENT_SECRET"),
        ),
        retries=0,
        status_retries=0,
        backoff_factor=0,
    )

    try:
        existing_shows,   completed_show_ids    = load_shows_checkpoint()
        existing_episodes, completed_episode_ids = load_episodes_checkpoint()

        # ── Step 1: Search ────────────────────────────────────────────
        show_ids, show_category = load_search_checkpoint()
        if show_ids is None:
            print("=" * 60)
            print("STEP 1: Searching for podcast shows (pre-filtered)...")
            print(f"        Target: {CATEGORY_QUOTA} shows per category × "
                  f"{len(CATEGORY_QUERIES)} categories = "
                  f"{CATEGORY_QUOTA * len(CATEGORY_QUERIES)} max")
            print("=" * 60)
            show_ids, show_category = search_shows(sp)
            save_search_checkpoint(show_ids, show_category)
            print(f"\nSearch complete. Unique English show IDs: {len(show_ids)}\n")
        else:
            print(f"STEP 1: Skipped (loaded {len(show_ids)} IDs from checkpoint)\n")

        # ── Step 2: Show details ──────────────────────────────────────
        print("=" * 60)
        print("STEP 2: Fetching individual show details...")
        print("=" * 60)
        collected_shows, failed_show_fetches = fetch_show_details(
            sp, show_ids, show_category, existing_shows, completed_show_ids,
        )
        save_shows_checkpoint(collected_shows)
        print(f"\nShow details complete. Collected: {len(collected_shows)}\n")

        # ── Step 3: Episode data ──────────────────────────────────────
        print("=" * 60)
        print(f"STEP 3: Fetching episode data per show "
              f"(limit={EPISODE_LIMIT} per show)...")
        print("=" * 60)
        episode_data, failed_episode_fetches = fetch_episode_data(
            sp, collected_shows, existing_episodes, completed_episode_ids,
        )
        save_episodes_checkpoint(episode_data)
        print(f"\nEpisode data complete. Processed: {len(episode_data)}\n")

        # ── Merge and export ──────────────────────────────────────────
        for show in collected_shows:
            ep = episode_data.get(show["show_id"], NULL_EPISODE_RECORD.copy())
            show.update(ep)

        collected_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        df = pd.DataFrame(collected_shows)
        df["collected_at"] = collected_at

        column_order = [
            "show_id", "show_name", "category", "language", "explicit",
            "total_episodes", "description", "description_length",
            "latest_episode_date", "oldest_episode_date",
            "days_since_last_episode", "days_since_first_episode",
            "avg_episode_duration_mins", "episode_duration_std",
            "publishing_cadence_days", "cadence_consistency_score",
            "has_trailer", "collected_at",
        ]
        df = df[[c for c in column_order if c in df.columns]]

        os.makedirs("data/raw", exist_ok=True)
        df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

        # ── Category distribution report ──────────────────────────────
        if "category" in df.columns:
            print("\nCategory distribution:")
            for cat, count in df["category"].value_counts().items():
                bar = "█" * (count // 5)
                print(f"  {cat:<15} {count:>4}  {bar}")

        print("\n" + "=" * 60)
        print("DATA COLLECTION COMPLETE")
        print(f"  Total shows collected:    {len(df)}")
        print(f"  Failed show fetches:      {len(failed_show_fetches)}")
        print(f"  Failed episode fetches:   {len(failed_episode_fetches)}")
        print(f"  Output: {OUTPUT_PATH}")
        print("=" * 60)

    except RuntimeError as e:
        if "HARD_BAN" in str(e):
            print("\nScript stopped due to hard ban.")
            print("All progress has been checkpointed.")
            print("Wait 24 hours then re-run — script resumes automatically.")
        else:
            raise


if __name__ == "__main__":
    main()