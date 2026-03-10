"""
Spotify Podcast Audience Enrichment — Podchaser GraphQL
=========================================================

Enriches the processed show dataset with audience response signals
from the Podchaser API, which the Spotify API does not expose.

What this script does:
    Reads 758 show_ids from spotify_shows_raw.csv, fetches 5 audience
    fields per show from Podchaser using the Spotify identifier lookup,
    and writes the enriched dataset to spotify_shows_audience.csv.

Signals collected from Podchaser:
    podchaser_rating_avg    -- average star rating (0-5), float
    podchaser_rating_count  -- number of ratings, int
    podchaser_review_count  -- number of written reviews, int
    podchaser_avg_ep_secs   -- average episode length in seconds, int
                               (divide by 60 to compare with avg_episode_duration_mins)
    podchaser_cadence_days  -- average days between episodes, float
                               (cross-validation signal for publishing_cadence_days)
    podchaser_found         -- True if Podchaser returned data for this show_id

Not-found handling:
    Shows not in Podchaser's index (smaller/regional podcasts) receive
    podchaser_found=False and NaN for all 5 signal columns.
    These shows are retained in the output — absence of audience data
    is itself a signal (low platform presence).

Checkpointing:
    Results are saved to data/raw/checkpoint_podchaser.csv every
    CHECKPOINT_EVERY shows and on any exit (clean or interrupted).
    On restart, already-fetched show_ids are skipped automatically.

Rate limiting:
    0.5 second sleep between requests (~6.3 minutes for 758 shows).
    429 responses: reads Retry-After header, sleeps, retries once.
    Second consecutive 429: saves checkpoint and exits cleanly.

Scope:
    Phase 5 — COLLECT ONLY. This script does not modify any downstream
    scripts. Integration of Podchaser signals into score_computation.py
    and feature_engineering.py is a Phase 6 decision.

Output:
    data/processed/spotify_shows_audience.csv  (758 rows, 28 columns)
    data/raw/checkpoint_podchaser.csv          (checkpoint, grows per run)
"""

import os
import sys
import time

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_PATH       = "data/processed/spotify_shows_raw.csv"
OUTPUT_PATH      = "data/processed/spotify_shows_audience.csv"
CHECKPOINT_PATH  = "data/raw/checkpoint_podchaser.csv"
PODCHASER_URL    = "https://api.podchaser.com/graphql"
SLEEP_BETWEEN    = 0.5    # seconds between requests
CHECKPOINT_EVERY = 50     # save checkpoint every N shows
RETRY_AFTER_DEFAULT = 30  # seconds to wait on 429 if header absent

CLIENT_ID     = os.getenv("PODCHASER_CLIENT_ID")
CLIENT_SECRET = os.getenv("PODCHASER_CLIENT_SECRET")

# Podchaser fields to fetch per show
AUDIENCE_COLS = [
    "podchaser_rating_avg",
    "podchaser_rating_count",
    "podchaser_review_count",
    "podchaser_avg_ep_secs",
    "podchaser_cadence_days",
]


# ---------------------------------------------------------------------------
# Token
# ---------------------------------------------------------------------------

def get_token():
    """Request a bearer token using client credentials grant.

    Called once at startup. Token TTL is typically 1 hour —
    sufficient for a 758-show run (~6.3 minutes at 0.5s/show).
    """
    if not CLIENT_ID or not CLIENT_SECRET:
        raise SystemExit(
            "Missing PODCHASER_CLIENT_ID or PODCHASER_CLIENT_SECRET in .env"
        )

    query = """
    mutation {
      requestAccessToken(input: {
        grant_type: CLIENT_CREDENTIALS
        client_id: "%s"
        client_secret: "%s"
      }) {
        access_token
        token_type
      }
    }
    """ % (CLIENT_ID, CLIENT_SECRET)

    r = requests.post(PODCHASER_URL, json={"query": query}, timeout=15)
    resp = r.json()

    if "errors" in resp:
        raise SystemExit(f"Token request failed: {resp['errors']}")
    if resp.get("data") is None:
        raise SystemExit(f"Token response missing 'data': {resp}")

    token = resp["data"]["requestAccessToken"]["access_token"]
    print(f"Token obtained: {token[:20]}...")
    return token


# ---------------------------------------------------------------------------
# Per-show fetch
# ---------------------------------------------------------------------------

PODCAST_QUERY = """
query {
  podcast(identifier: {id: "%s", type: SPOTIFY}) {
    title
    ratingAverage
    ratingCount
    reviewCount
    avgEpisodeLength
    daysBetweenEpisodes
  }
}
"""


def fetch_show(show_id, token):
    """Fetch Podchaser audience data for one Spotify show_id.

    Returns dict with 6 keys:
        podchaser_found        bool
        podchaser_rating_avg   float or None
        podchaser_rating_count int or None
        podchaser_review_count int or None
        podchaser_avg_ep_secs  int or None
        podchaser_cadence_days float or None

    Handles:
        - show not found (podcast field is null) -> found=False
        - errors key in response -> found=False, logged
        - 429 rate limit -> reads Retry-After, sleeps, retries once
        - second 429 -> raises RuntimeError("RATE_LIMIT") for caller
        - network/timeout errors -> found=False, logged
    """
    null_result = {
        "podchaser_found":        False,
        "podchaser_rating_avg":   None,
        "podchaser_rating_count": None,
        "podchaser_review_count": None,
        "podchaser_avg_ep_secs":  None,
        "podchaser_cadence_days": None,
    }

    headers = {"Authorization": f"Bearer {token}"}
    query   = PODCAST_QUERY % show_id

    for attempt in range(1, 3):  # max 2 attempts
        try:
            r = requests.post(
                PODCHASER_URL,
                json={"query": query},
                headers=headers,
                timeout=15,
            )
        except requests.exceptions.RequestException as e:
            print(f"    Network error ({show_id}): {e}")
            return null_result

        if r.status_code == 429:
            retry_after = int(r.headers.get("Retry-After", RETRY_AFTER_DEFAULT))
            if attempt == 1:
                print(f"    429 rate limit. Retry-After={retry_after}s. Sleeping...")
                time.sleep(retry_after + 1)
                continue
            else:
                print(f"    Second 429 in a row — saving checkpoint and exiting.")
                raise RuntimeError("RATE_LIMIT")

        if r.status_code != 200:
            print(f"    HTTP {r.status_code} ({show_id}) — skipping")
            return null_result

        resp = r.json()

        if "errors" in resp:
            print(f"    GraphQL error ({show_id}): {resp['errors']}")
            return null_result

        podcast = resp.get("data", {}).get("podcast")
        if podcast is None:
            # Show not found in Podchaser
            return null_result

        return {
            "podchaser_found":        True,
            "podchaser_rating_avg":   podcast.get("ratingAverage"),
            "podchaser_rating_count": podcast.get("ratingCount"),
            "podchaser_review_count": podcast.get("reviewCount"),
            "podchaser_avg_ep_secs":  podcast.get("avgEpisodeLength"),
            "podchaser_cadence_days": podcast.get("daysBetweenEpisodes"),
        }

    return null_result  # should not reach here


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def load_checkpoint():
    """Load already-fetched show_ids from checkpoint file.

    Returns DataFrame of completed rows, or empty DataFrame if no checkpoint.
    """
    if os.path.exists(CHECKPOINT_PATH):
        df = pd.read_csv(CHECKPOINT_PATH, dtype={"show_id": str})
        print(f"Checkpoint loaded: {len(df)} shows already fetched")
        return df
    return pd.DataFrame()


def save_checkpoint(results):
    """Save current results list to checkpoint CSV."""
    if not results:
        return
    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    df.to_csv(CHECKPOINT_PATH, index=False, encoding="utf-8")


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------

def print_validation_report(df):
    """Print audience data coverage and signal quality summary."""
    print("\n" + "=" * 60)
    print("AUDIENCE ENRICHMENT — VALIDATION REPORT")
    print("=" * 60)

    total = len(df)
    found = int(df["podchaser_found"].sum())
    not_found = total - found

    print(f"\n1. Coverage:")
    print(f"   Total shows:      {total}")
    print(f"   Found in Podchaser: {found} ({found/total*100:.1f}%)")
    print(f"   Not found:          {not_found} ({not_found/total*100:.1f}%)")

    print(f"\n2. Field coverage (among found={found} shows):")
    found_df = df[df["podchaser_found"] == True]
    for col in AUDIENCE_COLS:
        non_null = int(found_df[col].notna().sum())
        pct = non_null / found * 100 if found > 0 else 0
        print(f"   {col:<30} {non_null:>4}/{found} ({pct:.1f}% non-null)")

    if found > 0:
        print(f"\n3. Signal distributions (non-null values):")
        for col in ["podchaser_rating_avg", "podchaser_rating_count",
                    "podchaser_review_count"]:
            s = found_df[col].dropna()
            if len(s) > 0:
                print(f"   {col}:")
                print(f"     min={s.min():.2f}  median={s.median():.2f}  "
                      f"mean={s.mean():.2f}  max={s.max():.2f}  n={len(s)}")

    print(f"\n4. Null counts (full dataset):")
    for col in AUDIENCE_COLS + ["podchaser_found"]:
        null_ct = int(df[col].isnull().sum())
        print(f"   {col:<30} {null_ct} nulls")

    print(f"\n5. Sample rows (first 5 found):")
    sample_cols = ["show_id", "show_name", "podchaser_found",
                   "podchaser_rating_avg", "podchaser_rating_count"]
    sample = df[df["podchaser_found"] == True][sample_cols].head(5)
    print(sample.to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== Audience Enrichment — Podchaser ===")
    print(f"Input:  {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")

    # Load base dataset
    base_df = pd.read_csv(INPUT_PATH, dtype={"show_id": str})
    print(f"\nLoaded {INPUT_PATH} — {len(base_df)} shows")

    # Load checkpoint — skip already-fetched show_ids
    checkpoint_df = load_checkpoint()
    fetched_ids   = set(checkpoint_df["show_id"].tolist()) if len(checkpoint_df) > 0 else set()

    remaining = base_df[~base_df["show_id"].isin(fetched_ids)].copy()
    print(f"Already fetched: {len(fetched_ids)}  |  Remaining: {len(remaining)}")

    if len(remaining) == 0:
        print("All shows already fetched. Skipping to output assembly.")
        results = checkpoint_df.to_dict("records")
    else:
        # Get bearer token once
        print()
        token = get_token()

        # Fetch loop
        results = checkpoint_df.to_dict("records") if len(checkpoint_df) > 0 else []

        print(f"\nFetching {len(remaining)} shows at {SLEEP_BETWEEN}s/show "
              f"(~{len(remaining) * SLEEP_BETWEEN / 60:.1f} min)...\n")

        try:
            for i, (_, row) in enumerate(remaining.iterrows(), 1):
                show_id   = row["show_id"]
                show_name = row["show_name"]

                audience  = fetch_show(show_id, token)
                result    = {"show_id": show_id, "show_name": show_name}
                result.update(audience)
                results.append(result)

                status = "FOUND" if audience["podchaser_found"] else "not found"
                rating = (f"rating={audience['podchaser_rating_avg']:.2f}"
                          if audience["podchaser_rating_avg"] is not None else "")
                print(f"  [{i + len(fetched_ids):>4}/{len(base_df)}] "
                      f"{show_name[:45]:<45}  {status}  {rating}")

                # Checkpoint every N shows
                if i % CHECKPOINT_EVERY == 0:
                    save_checkpoint(results)
                    print(f"    --- Checkpoint saved ({len(results)} shows) ---")

                time.sleep(SLEEP_BETWEEN)

        except RuntimeError as e:
            if str(e) == "RATE_LIMIT":
                print("\nRate limit hit — saving checkpoint before exit.")
                save_checkpoint(results)
                print(f"Checkpoint saved: {len(results)} shows.")
                print("Re-run the script to resume from this point.")
                sys.exit(0)
            raise

        except KeyboardInterrupt:
            print("\nInterrupted — saving checkpoint before exit.")
            save_checkpoint(results)
            print(f"Checkpoint saved: {len(results)} shows.")
            print("Re-run the script to resume.")
            sys.exit(0)

        finally:
            # Always save on any exit
            save_checkpoint(results)

    # Assemble final output
    print("\n=== Assembling output ===")
    audience_df = pd.DataFrame(results, dtype=object)
    audience_df = audience_df[["show_id"] + AUDIENCE_COLS + ["podchaser_found"]]

    # Cast types cleanly
    audience_df["podchaser_found"]        = audience_df["podchaser_found"].astype(bool)
    audience_df["podchaser_rating_avg"]   = pd.to_numeric(audience_df["podchaser_rating_avg"], errors="coerce")
    audience_df["podchaser_rating_count"] = pd.to_numeric(audience_df["podchaser_rating_count"], errors="coerce")
    audience_df["podchaser_review_count"] = pd.to_numeric(audience_df["podchaser_review_count"], errors="coerce")
    audience_df["podchaser_avg_ep_secs"]  = pd.to_numeric(audience_df["podchaser_avg_ep_secs"], errors="coerce")
    audience_df["podchaser_cadence_days"] = pd.to_numeric(audience_df["podchaser_cadence_days"], errors="coerce")

    # Left-join audience data onto base dataset
    out = base_df.merge(audience_df, on="show_id", how="left")

    # Shows with no fetch result at all (shouldn't happen, but guard)
    out["podchaser_found"] = out["podchaser_found"].fillna(False).astype(bool)

    print_validation_report(out)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"\nSaved {len(out)} rows x {len(out.columns)} columns -> {OUTPUT_PATH}")
    print("Audience enrichment complete.")


if __name__ == "__main__":
    main()
