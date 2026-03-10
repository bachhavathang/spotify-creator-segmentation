"""
Spotify Podcast Data Processing & Cleaning Pipeline
=====================================================

Reads and merges two checkpoint files produced by data_collection.py:
    - data/raw/checkpoint_shows.csv     (792 rows, 8 columns)
    - data/raw/checkpoint_episodes.csv  (409 rows, 10 columns)

Produces a single clean, analysis-ready dataset for creator segmentation
via K-Means clustering.

Cleaning decisions and rationale:
    1. Episode merge — checkpoint_episodes.csv is left-joined onto shows
       on show_id. Shows with no episode row (ban hit mid-collection) or
       a null episode row (NoneType API failure) receive
       episode_data_available=False. These shows are RETAINED — their
       show metadata is still valid for clustering; episode signals
       will be null and handled by feature_engineering.py.
    2. has_trailer cast — the episodes checkpoint stores has_trailer as
       object (True/False/NaN). Cast to bool after merge, NaN → False.
    3. Language normalization — all English variants (en-US, en-GB,
       en-AU, en-CA) collapse to "en". The regional suffix carries no
       analytical value for clustering podcast creator behavior.
    4. Low-signal removal — shows with <= 5 total episodes lack enough
       publishing history to derive meaningful cadence or consistency
       features; they are dropped outright.
    5. Duplicate name resolution — show names are deduplicated
       case-insensitively AFTER the episode merge, so we can compare
       episode data availability before deciding which duplicate to keep.
       We keep the entry with the higher episode count as canonical.
    6. Winsorization at p99 — a small number of daily news/radio shows
       have 3,000+ episodes, which would dominate K-Means distance
       calculations. Capping at the 99th percentile preserves their
       "high volume" signal via a boolean flag without distorting
       cluster centroids. total_episodes_raw retains the original count.
    7. Low-effort description flag — descriptions under 50 characters
       are flagged (not dropped) because sparse metadata is itself a
       meaningful creator-behavior signal for segmentation.
    8. Log-transformed episode count — log1p(total_episodes_raw) uses
       the ORIGINAL count (not winsorized) to preserve the true platform
       maturity signal. is_high_volume already captures the outlier
       status separately.

Output:
    data/processed/spotify_shows_raw.csv (~766 rows, 22 columns)
    Fed into score_computation.py and feature_engineering.py.
"""

import os

import numpy as np
import pandas as pd

SHOWS_PATH    = "data/raw/checkpoint_shows.csv"
EPISODES_PATH = "data/raw/checkpoint_episodes.csv"
OUTPUT_PATH   = "data/processed/spotify_shows_raw.csv"


def main():
    # ── STEP 1: Load shows ───────────────────────────────────────────────
    print("\n=== STEP 1: Load show metadata ===")
    shows = pd.read_csv(SHOWS_PATH, dtype={"show_id": str})
    shows["show_name"] = shows["show_name"].str.strip()
    print(f"Loaded {SHOWS_PATH}")
    print(f"Shape: {shows.shape}")
    input_rows = len(shows)

    # ── STEP 2: Load episodes and merge ──────────────────────────────────
    print("\n=== STEP 2: Load episodes and merge ===")
    episodes = pd.read_csv(EPISODES_PATH, dtype={"show_id": str})
    print(f"Loaded {EPISODES_PATH}")
    print(f"Shape: {episodes.shape}")

    df = shows.merge(episodes, on="show_id", how="left")
    print(f"After left merge on show_id: {df.shape}")

    # ── STEP 3: Post-merge type fixes ────────────────────────────────────
    print("\n=== STEP 3: Post-merge type fixes ===")

    # has_trailer: object (True/False/NaN) → bool, NaN → False
    df["has_trailer"] = df["has_trailer"].fillna(False).astype(bool)
    print(f"has_trailer cast to bool  "
          f"(True={df['has_trailer'].sum()}, False={(~df['has_trailer']).sum()})")

    # episode_data_available: True if avg_episode_duration_mins is not null
    # Covers both: null episode row (NoneType failure) AND missing row (ban)
    df["episode_data_available"] = df["avg_episode_duration_mins"].notna()
    true_ct  = int(df["episode_data_available"].sum())
    false_ct = int((~df["episode_data_available"]).sum())
    print(f"episode_data_available    (True={true_ct}, False={false_ct})")

    # ── STEP 4: Language normalization ───────────────────────────────────
    print("\n=== STEP 4: Language normalization ===")
    print(f"Unique languages BEFORE: {sorted(df['language'].unique())}")
    df["language"] = df["language"].str[:2]   # en-US → en, en-GB → en, etc.
    print(f"Unique languages AFTER:  {sorted(df['language'].unique())}")

    # ── STEP 5: Drop low-signal shows ────────────────────────────────────
    print("\n=== STEP 5: Drop low-signal shows ===")
    before = len(df)
    df = df[df["total_episodes"] > 5].copy()
    dropped_low_episodes = before - len(df)
    print(f"Dropped {dropped_low_episodes} shows with total_episodes <= 5")
    print(f"Rows remaining: {len(df)}")

    # ── STEP 6: Resolve duplicate show names ─────────────────────────────
    # Deduplicate AFTER merge so episode data informs which duplicate to keep.
    # Case-insensitive match to catch variants like "Entrepreneurs On Fire"
    # vs "Entrepreneurs on Fire".
    print("\n=== STEP 6: Resolve duplicate show names ===")
    df["_name_lower"] = df["show_name"].str.lower().str.strip()
    dup_names = df[df.duplicated("_name_lower", keep=False)]["show_name"].unique()

    if len(dup_names) > 0:
        for name in dup_names:
            name_lower = name.lower().strip()
            subset = df[df["_name_lower"] == name_lower].sort_values(
                "total_episodes", ascending=False
            )
            kept = subset.iloc[0]
            print(f"  '{name}' — kept show_id={kept['show_id']} "
                  f"(total_episodes={kept['total_episodes']}, "
                  f"episode_data={kept['episode_data_available']})")
    else:
        print("  No duplicate show names found.")

    before = len(df)
    df = (
        df.sort_values("total_episodes", ascending=False)
          .drop_duplicates("_name_lower", keep="first")
    )
    df = df.drop(columns=["_name_lower"])
    dropped_duplicate_names = before - len(df)
    print(f"Dropped {dropped_duplicate_names} duplicate-name rows")
    print(f"Rows remaining: {len(df)}")

    # ── STEP 7: Winsorize total_episodes at p99 ──────────────────────────
    print("\n=== STEP 7: Winsorize total_episodes at p99 ===")
    p99 = int(np.percentile(df["total_episodes"], 99))
    df["total_episodes_raw"] = df["total_episodes"].copy()
    df["is_high_volume"] = df["total_episodes"] > p99
    winsorized_count = int(df["is_high_volume"].sum())
    df["total_episodes"] = df["total_episodes"].clip(upper=p99)
    print(f"p99 cap value:   {p99}")
    print(f"Rows winsorized: {winsorized_count}")

    # ── STEP 8: Flag low-effort descriptions ─────────────────────────────
    print("\n=== STEP 8: Flag low-effort descriptions ===")
    df["low_effort_description"] = df["description_length"] < 50
    low_effort_flagged = int(df["low_effort_description"].sum())
    print(f"Flagged {low_effort_flagged} shows with description_length < 50")

    # ── STEP 9: Add log-transformed episode count ────────────────────────
    # Uses total_episodes_raw (not winsorized) to preserve the true
    # platform maturity signal. is_high_volume captures outlier status
    # separately, so winsorizing the log input would double-penalise.
    print("\n=== STEP 9: Add log-transformed episode count ===")
    df["log_total_episodes"] = np.log1p(df["total_episodes_raw"])
    print(f"log_total_episodes from total_episodes_raw  "
          f"(min={df['log_total_episodes'].min():.3f}, "
          f"max={df['log_total_episodes'].max():.3f})")

    # ── STEP 10: Validate and report ─────────────────────────────────────
    print("\n=== STEP 10: Validation report ===")
    print(f"\nFinal shape: {df.shape}")

    print("\nNull counts per column:")
    nulls = df.isnull().sum()
    for col, cnt in nulls.items():
        if cnt > 0:
            print(f"  {col}: {cnt}")
    if nulls.sum() == 0:
        print("  (none)")

    print("\nCategory distribution:")
    cat_counts = df["category"].value_counts()
    cat_pct    = df["category"].value_counts(normalize=True) * 100
    for cat in cat_counts.index:
        print(f"  {cat}: {cat_counts[cat]}  ({cat_pct[cat]:.1f}%)")

    print("\nLanguage distribution:")
    for lang, cnt in df["language"].value_counts().items():
        print(f"  {lang}: {cnt}")

    te = df["total_episodes"]
    print("\ntotal_episodes stats (winsorized):")
    print(f"  min={te.min()}, p25={int(np.percentile(te, 25))}, "
          f"median={int(np.percentile(te, 50))}, "
          f"p75={int(np.percentile(te, 75))}, max={te.max()}")

    dl = df["description_length"]
    print("\ndescription_length stats:")
    print(f"  min={dl.min()}, p25={int(np.percentile(dl, 25))}, "
          f"median={int(np.percentile(dl, 50))}, "
          f"p75={int(np.percentile(dl, 75))}, max={dl.max()}")

    print(f"\nexplicit:               True={int(df['explicit'].sum())}, "
          f"False={int((~df['explicit']).sum())}")
    print(f"low_effort_description: True={low_effort_flagged}")
    print(f"is_high_volume:         True={winsorized_count}")
    print(f"has_trailer:            True={int(df['has_trailer'].sum())}, "
          f"False={int((~df['has_trailer']).sum())}")

    # Episode data coverage report
    ep_true  = int(df["episode_data_available"].sum())
    ep_false = int((~df["episode_data_available"]).sum())
    print(f"\nepisode_data_available: True={ep_true} ({ep_true/len(df)*100:.1f}%), "
          f"False={ep_false} ({ep_false/len(df)*100:.1f}%)")

    print("\nNull counts — episode signal columns:")
    ep_cols = [
        "avg_episode_duration_mins", "publishing_cadence_days",
        "cadence_consistency_score", "days_since_last_episode", "has_trailer",
    ]
    for col in ep_cols:
        null_ct = int(df[col].isnull().sum()) if col != "has_trailer" else 0
        print(f"  {col}: {null_ct}")

    # ── STEP 11: Save ────────────────────────────────────────────────────
    print("\n=== STEP 11: Save ===")

    column_order = [
        # Show identity
        "show_id",
        "show_name",
        "category",
        "language",
        "explicit",
        # Episode count signals
        "total_episodes",
        "total_episodes_raw",
        "log_total_episodes",
        "is_high_volume",
        # Description signals
        "description",
        "description_length",
        "low_effort_description",
        # Episode behavioural signals (null if episode_data_available=False)
        "latest_episode_date",
        "oldest_episode_date",
        "days_since_last_episode",
        "days_since_first_episode",
        "avg_episode_duration_mins",
        "episode_duration_std",
        "publishing_cadence_days",
        "cadence_consistency_score",
        "has_trailer",
        # Data quality flag
        "episode_data_available",
    ]
    df = df[column_order]

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Saved {len(df)} rows × {len(df.columns)} columns → {OUTPUT_PATH}")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n=== PIPELINE SUMMARY ===")
    summary = {
        "input_rows":              input_rows,
        "output_rows":             len(df),
        "dropped_low_episodes":    dropped_low_episodes,
        "dropped_duplicate_names": dropped_duplicate_names,
        "winsorized_count":        winsorized_count,
        "low_effort_flagged":      low_effort_flagged,
        "episode_data_available":  ep_true,
        "episode_data_missing":    ep_false,
    }
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
