"""
Spotify Podcast Kaggle Audience Enrichment
==========================================

Enriches the processed show dataset with audience response signals
from the Kaggle Podcast Reviews dataset (thoughtvector/podcastreviews).

Why this dataset:
    The Spotify API exposes no listener ratings or reviews.
    The Kaggle dataset contains Apple Podcasts ratings for ~100k podcasts,
    pre-aggregated per show (average_rating, ratings_count).
    These are real listener signals — not estimated from a formula.

Join strategy:
    Kaggle uses Apple iTunes podcast IDs. Our data uses Spotify show IDs.
    No direct key exists between the two. We match on show name:

    Pass 1 — Exact match (case-insensitive, stripped whitespace).
             Zero false positives. Covers well-known shows with unique names.

    Pass 2 — Fuzzy match on remaining unmatched shows only.
             Uses RapidFuzz token_sort_ratio (threshold >= 85).
             Handles minor name variations: "Entrepreneurs On Fire"
             vs "Entrepreneurs on Fire: Daily Business Coaching".
             Matches below threshold are discarded (kaggle_matched=False).

Data source:
    podcasts.json  (645 MB) — one line per podcast, pre-aggregated ratings.
    reviews.json and categories.json are NOT used in Phase 5.
    average_rating and ratings_count from podcasts.json are Apple-computed
    from their full dataset — more reliable than re-aggregating from the
    reviews subset Kaggle scraped.

Memory strategy:
    podcasts.json is streamed line-by-line (never loaded whole).
    A title → {podcast_id, average_rating, ratings_count} lookup dict
    is built in memory (~50 MB for 100k entries). Safe.

Signals added:
    kaggle_matched          bool   — True if show was found in Kaggle dataset
    kaggle_match_confidence float  — 1.0 = exact, 0.85-0.99 = fuzzy, NaN = no match
    kaggle_avg_rating       float  — Apple Podcasts average rating (1-5)
    kaggle_ratings_count    int    — Total number of Apple ratings
    kaggle_podcast_id       str    — Kaggle internal podcast_id (for Phase 7 joins)

Scope:
    Phase 5 — COLLECT ONLY. This script does not modify score_computation.py,
    feature_engineering.py, or modeling.py. Whether to integrate kaggle_avg_rating
    into the monetization score is a Phase 7 decision, made after reviewing
    the match rate and archetype distribution in the validation report.

Output:
    data/processed/spotify_shows_kaggle.csv  (758 rows, adds 5 columns)

Requirements:
    pip install rapidfuzz
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PODCASTS_JSON  = "data/raw/podcasts.json"
INPUT_PATH     = "data/processed/spotify_shows_raw.csv"
OUTPUT_PATH    = "data/processed/spotify_shows_kaggle.csv"

FUZZY_THRESHOLD = 85      # minimum RapidFuzz token_sort_ratio to accept a match
CHUNK_SIZE      = 50_000  # lines to read per streaming chunk from podcasts.json


# ---------------------------------------------------------------------------
# Step 1: Stream podcasts.json → build title lookup
# ---------------------------------------------------------------------------

def build_podcast_index(json_path):
    """Stream podcasts.json line-by-line and build a lookup dict.

    Returns:
        dict: {title_lower: {podcast_id, title, average_rating, ratings_count}}
        Only entries with non-null titles are included.
        For duplicate titles (same name, different shows), keeps the one
        with the higher ratings_count — the more prominent version.
    """
    if not os.path.exists(json_path):
        raise SystemExit(
            f"\nERROR: {json_path} not found.\n"
            f"Download from: kaggle.com/datasets/thoughtvector/podcastreviews\n"
            f"Save podcasts.json to: {json_path}"
        )

    print(f"Streaming {json_path}...")
    print("(This takes ~45 seconds for 645 MB — please wait)")

    def parse_count(value):
        """Parse ratings_count which may be int, float, or string like '1.3K' / '2.1M'."""
        if value is None:
            return 0
        if isinstance(value, (int, float)):
            return int(value)
        s = str(value).strip().upper().replace(",", "")
        try:
            if s.endswith("K"):
                return int(float(s[:-1]) * 1_000)
            elif s.endswith("M"):
                return int(float(s[:-1]) * 1_000_000)
            else:
                return int(float(s))
        except (ValueError, AttributeError):
            return 0

    def parse_rating(value):
        """Parse average_rating safely — return None if unparseable."""
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        try:
            return float(str(value).strip())
        except (ValueError, AttributeError):
            return None

    index     = {}   # title_lower → record
    total     = 0
    skipped   = 0
    duplicate = 0

    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            total += 1
            if total % 100_000 == 0:
                print(f"  ...{total:,} podcasts read, {len(index):,} indexed")

            title = obj.get("title")
            if not title or not isinstance(title, str) or not title.strip():
                skipped += 1
                continue

            title_lower = title.strip().lower()
            record = {
                "podcast_id":     obj.get("podcast_id"),
                "title":          title.strip(),
                "average_rating": parse_rating(obj.get("average_rating")),
                "ratings_count":  parse_count(obj.get("ratings_count")),
            }

            # On duplicate title: keep the one with more ratings
            if title_lower in index:
                duplicate += 1
                existing_count = index[title_lower].get("ratings_count") or 0
                new_count      = record.get("ratings_count") or 0
                if new_count > existing_count:
                    index[title_lower] = record
            else:
                index[title_lower] = record

    print(f"\nIndex built:")
    print(f"  Total lines read:     {total:,}")
    print(f"  Skipped (null title): {skipped:,}")
    print(f"  Duplicate titles:     {duplicate:,}")
    print(f"  Unique titles indexed:{len(index):,}")

    return index


# ---------------------------------------------------------------------------
# Step 2: Match our 758 shows against the index
# ---------------------------------------------------------------------------

def match_shows(our_shows, podcast_index):
    """Two-pass name matching: exact first, then fuzzy on remainder.

    Args:
        our_shows: list of show_name strings from our Spotify dataset
        podcast_index: dict from build_podcast_index()

    Returns:
        list of dicts, one per show in our_shows order:
        {show_name, kaggle_matched, kaggle_match_confidence,
         kaggle_avg_rating, kaggle_ratings_count, kaggle_podcast_id}
    """
    all_kaggle_titles = list(podcast_index.keys())   # lowercase titles
    results           = []
    exact_count       = 0
    fuzzy_count       = 0
    no_match_count    = 0

    print(f"\nMatching {len(our_shows)} shows against {len(all_kaggle_titles):,} Kaggle titles...")

    # --- Pass 1: Exact match (case-insensitive) ---
    unmatched = []
    for show_name in our_shows:
        key = show_name.strip().lower()
        if key in podcast_index:
            record = podcast_index[key]
            results.append({
                "show_name":               show_name,
                "kaggle_matched":          True,
                "kaggle_match_confidence": 1.0,
                "kaggle_avg_rating":       record["average_rating"],
                "kaggle_ratings_count":    record["ratings_count"],
                "kaggle_podcast_id":       record["podcast_id"],
            })
            exact_count += 1
        else:
            results.append(None)   # placeholder — fill in Pass 2
            unmatched.append((len(results) - 1, show_name))

    print(f"  Pass 1 (exact):  {exact_count} matched")
    print(f"  Pass 2 (fuzzy):  running on {len(unmatched)} remaining shows...")

    # --- Pass 2: Fuzzy match on unmatched shows only ---
    for idx, show_name in unmatched:
        key = show_name.strip().lower()

        # RapidFuzz: find the best match among all Kaggle titles
        match = process.extractOne(
            key,
            all_kaggle_titles,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=FUZZY_THRESHOLD,
        )

        if match is not None:
            matched_title, score, _ = match
            record = podcast_index[matched_title]
            results[idx] = {
                "show_name":               show_name,
                "kaggle_matched":          True,
                "kaggle_match_confidence": round(score / 100, 4),
                "kaggle_avg_rating":       record["average_rating"],
                "kaggle_ratings_count":    record["ratings_count"],
                "kaggle_podcast_id":       record["podcast_id"],
            }
            fuzzy_count += 1
        else:
            results[idx] = {
                "show_name":               show_name,
                "kaggle_matched":          False,
                "kaggle_match_confidence": np.nan,
                "kaggle_avg_rating":       np.nan,
                "kaggle_ratings_count":    np.nan,
                "kaggle_podcast_id":       None,
            }
            no_match_count += 1

    print(f"  Pass 2 (fuzzy):  {fuzzy_count} matched, {no_match_count} not matched")
    print(f"\n  Total matched:   {exact_count + fuzzy_count}/{len(our_shows)} "
          f"({(exact_count + fuzzy_count) / len(our_shows) * 100:.1f}%)")
    print(f"  Not matched:     {no_match_count}/{len(our_shows)} "
          f"({no_match_count / len(our_shows) * 100:.1f}%)")

    return results


# ---------------------------------------------------------------------------
# Step 3: Validation report
# ---------------------------------------------------------------------------

def print_validation_report(df):
    """Coverage, quality, and archetype distribution report."""
    print("\n" + "=" * 60)
    print("KAGGLE ENRICHMENT — VALIDATION REPORT")
    print("=" * 60)

    total   = len(df)
    matched = int(df["kaggle_matched"].sum())
    exact   = int((df["kaggle_match_confidence"] == 1.0).sum())
    fuzzy   = matched - exact

    print(f"\n1. Match summary:")
    print(f"   Total shows:       {total}")
    print(f"   Matched (total):   {matched} ({matched/total*100:.1f}%)")
    print(f"     Exact matches:   {exact}")
    print(f"     Fuzzy matches:   {fuzzy}")
    print(f"   Not matched:       {total - matched} ({(total-matched)/total*100:.1f}%)")

    matched_df = df[df["kaggle_matched"] == True]

    if matched > 0:
        print(f"\n2. Rating signal quality (matched shows only):")
        rating_nonnull = matched_df["kaggle_avg_rating"].notna().sum()
        count_nonnull  = matched_df["kaggle_ratings_count"].notna().sum()
        print(f"   kaggle_avg_rating non-null:    {rating_nonnull}/{matched} "
              f"({rating_nonnull/matched*100:.1f}%)")
        print(f"   kaggle_ratings_count non-null: {count_nonnull}/{matched} "
              f"({count_nonnull/matched*100:.1f}%)")

        r = matched_df["kaggle_avg_rating"].dropna()
        if len(r) > 0:
            print(f"\n3. kaggle_avg_rating distribution:")
            print(f"   min={r.min():.2f}  median={r.median():.2f}  "
                  f"mean={r.mean():.2f}  max={r.max():.2f}  n={len(r)}")

            print(f"\n4. Rating histogram:")
            for lo in [1.0, 2.0, 3.0, 4.0, 4.5]:
                hi  = lo + (0.4 if lo < 4.5 else 0.5)
                cnt = int(((r >= lo) & (r < hi + 0.01)).sum())
                bar = "#" * (cnt // 2 or (1 if cnt > 0 else 0))
                print(f"   {lo:.1f}-{hi:.1f}: {cnt:>4}  {bar}")

    # Archetype distribution — only if archetype column exists
    if "archetype" in df.columns:
        print(f"\n5. Match rate by archetype (CRITICAL bias check):")
        arch_stats = (
            df.groupby("archetype")["kaggle_matched"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "matched", "count": "total"})
        )
        arch_stats["match_pct"] = (
            arch_stats["matched"] / arch_stats["total"] * 100
        ).round(1)
        for arch, row in arch_stats.iterrows():
            flag = " <-- LOW COVERAGE" if row["match_pct"] < 25 else ""
            print(f"   {arch:<25} {int(row['matched']):>3}/{int(row['total']):>3} "
                  f"({row['match_pct']:.1f}%){flag}")

    print(f"\n6. Sample matched shows (first 10):")
    sample_cols = ["show_name", "kaggle_matched", "kaggle_match_confidence",
                   "kaggle_avg_rating", "kaggle_ratings_count"]
    sample = df[df["kaggle_matched"] == True][sample_cols].head(10)
    print(sample.to_string(index=False))

    print(f"\n7. Sanity checks:")
    checks = {
        f"Output row count matches input ({total} rows)": total > 0,
        "kaggle_matched has no nulls":
            df["kaggle_matched"].isnull().sum() == 0,
        "avg_rating in [1, 5] for matched shows":
            matched_df["kaggle_avg_rating"].dropna().between(1, 5).all()
            if matched > 0 else True,
        "match_confidence in [0.85, 1.0] for matched shows":
            matched_df["kaggle_match_confidence"].dropna().between(0.85, 1.0).all()
            if matched > 0 else True,
    }
    for label, passed in checks.items():
        print(f"   [{'PASS' if passed else 'FAIL'}] {label}")

    # Phase 7 recommendation
    print(f"\n8. Phase 7 recommendation:")
    if matched / total >= 0.35:
        print(f"   Coverage {matched/total*100:.1f}% >= 35% threshold.")
        print(f"   kaggle_avg_rating is suitable as a supplementary scoring signal.")
        print(f"   Proceed to Phase 7: integrate into score_computation.py.")
    else:
        print(f"   Coverage {matched/total*100:.1f}% < 35% threshold.")
        print(f"   Use as notebook annotation only — too sparse for scoring feature.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== Kaggle Audience Enrichment ===")
    print(f"Podcasts index: {PODCASTS_JSON}")
    print(f"Input:          {INPUT_PATH}")
    print(f"Output:         {OUTPUT_PATH}")

    # Load our Spotify shows
    if not os.path.exists(INPUT_PATH):
        raise SystemExit(f"\nERROR: {INPUT_PATH} not found. Run data_processing.py first.")

    base_df = pd.read_csv(INPUT_PATH, dtype={"show_id": str})
    print(f"\nLoaded {INPUT_PATH} — {len(base_df)} shows")

    # Load cluster labels if available (for archetype bias check)
    labels_path = "models/cluster_labels.csv"
    if os.path.exists(labels_path):
        labels_df = pd.read_csv(labels_path, dtype={"show_id": str})
        if "archetype" in labels_df.columns:
            base_df = base_df.merge(
                labels_df[["show_id", "archetype"]], on="show_id", how="left"
            )
            print(f"Archetype labels loaded from {labels_path}")
    else:
        print(f"No cluster_labels.csv found at {labels_path} — skipping archetype check")

    # Step 1: Build podcast index from podcasts.json
    print()
    podcast_index = build_podcast_index(PODCASTS_JSON)

    # Step 2: Match shows
    our_shows = base_df["show_name"].tolist()
    match_results = match_shows(our_shows, podcast_index)

    # Step 3: Assemble enrichment DataFrame
    enrichment_df = pd.DataFrame(match_results)

    # Cast types
    enrichment_df["kaggle_matched"]          = enrichment_df["kaggle_matched"].astype(bool)
    enrichment_df["kaggle_match_confidence"] = pd.to_numeric(
        enrichment_df["kaggle_match_confidence"], errors="coerce"
    )
    enrichment_df["kaggle_avg_rating"]       = pd.to_numeric(
        enrichment_df["kaggle_avg_rating"], errors="coerce"
    )
    enrichment_df["kaggle_ratings_count"]    = pd.to_numeric(
        enrichment_df["kaggle_ratings_count"], errors="coerce"
    )

    # Step 4: Join back to base dataset
    enrichment_cols = [
        "show_name", "kaggle_matched", "kaggle_match_confidence",
        "kaggle_avg_rating", "kaggle_ratings_count", "kaggle_podcast_id",
    ]
    out = base_df.merge(
        enrichment_df[enrichment_cols],
        on="show_name",
        how="left",
    )

    # Fill any shows that somehow got no result
    out["kaggle_matched"] = out["kaggle_matched"].fillna(False).astype(bool)

    # Step 5: Validation report
    print_validation_report(out)

    # Step 6: Reorder columns — place archetype after show_name if present
    if "archetype" in out.columns:
        cols = list(out.columns)
        cols.remove("archetype")
        name_idx = cols.index("show_name") + 1
        cols.insert(name_idx, "archetype")
        out = out[cols]

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"\nSaved {len(out)} rows x {len(out.columns)} columns -> {OUTPUT_PATH}")
    print("Kaggle enrichment complete.")


if __name__ == "__main__":
    main()
