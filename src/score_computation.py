"""
Spotify Podcast Creator Score Computation
==========================================

Reads the processed podcast dataset (spotify_shows_raw.csv) and adds
3 computed columns:

    est_completion_rate         — estimated listener completion rate (0–1)
    monetization_readiness_score — composite readiness score (0–100)
    monetization_tier           — label bucket from score bins

Signal sources:
    REAL (from data_processing.py + Spotify API):
        avg_episode_duration_mins, cadence_consistency_score,
        publishing_cadence_days, days_since_last_episode,
        log_total_episodes, description_length, explicit,
        episode_data_available

    COMPUTED (added by this script):
        est_completion_rate           — formula from real signals where
                                        available; category-median fallback
                                        for shows with episode_data_available=False
        monetization_readiness_score  — weighted composite of 6 normalised signals
        monetization_tier             — 5-label tier from score bins

Null handling:
    Shows where episode_data_available=False (ban hit mid-collection or
    NoneType API failure) receive fallback values for duration and
    cadence_consistency in the completion rate formula. Their scores
    are valid but lower-confidence than shows with real episode data.
    The est_completion_rate_source column records which path was taken:
    'real' or 'fallback'.

Output:
    data/processed/spotify_shows_scored.csv (758 rows, 26 columns)
    Fed into feature_engineering.py for scaling and K-Means clustering.
"""

import os

import numpy as np
import pandas as pd

INPUT_PATH  = "data/processed/spotify_shows_raw.csv"
OUTPUT_PATH = "data/processed/spotify_shows_scored.csv"

# Fallback duration medians by category — used ONLY when
# episode_data_available=False. Source: Edison Research Infinite Dial 2024.
# cadence_consistency fallback: 6.0 = midpoint of the 0–12 stdev scale,
# representing average consistency (neither highly regular nor erratic).
DURATION_FALLBACK = {
    "news":       25,
    "business":   45,
    "technology": 50,
    "education":  38,
    "health":     42,
    "society":    40,
    "sports":     55,
    "true_crime": 52,
    "comedy":     60,
    "arts":       48,
}
DURATION_FALLBACK_DEFAULT      = 45
CADENCE_CONSISTENCY_FALLBACK   = 6.0   # neutral midpoint; no real stdev available


# ---------------------------------------------------------------------------
# Score functions — keep only what is computed, not simulated
# ---------------------------------------------------------------------------


def compute_completion_rate(df):
    """Compute est_completion_rate (0–1) and est_completion_rate_source.

    Uses real episode signals where episode_data_available=True.
    Falls back to category-median duration and neutral cadence_consistency
    for shows where episode data was not collected.

    Formula (Spotify/Chartable 2023 completion benchmarks):
        base = 0.52  (industry average)
        - duration_penalty: each minute over 30 reduces completion ~0.4%
        + consistency_bonus: lower stdev → more habitual listeners
        + effort_bonus: longer descriptions proxy for production quality
        +/- explicit_adj: explicit content has marginally lower completion
    """
    n = len(df)

    # Duration: real where available, category fallback otherwise
    dur_real = df["avg_episode_duration_mins"].values.copy()
    dur_fallback = df["category"].map(DURATION_FALLBACK).fillna(
        DURATION_FALLBACK_DEFAULT
    ).values
    duration = np.where(df["episode_data_available"].values, dur_real, dur_fallback)

    # Cadence consistency: real where available, neutral fallback otherwise
    cons_real = df["cadence_consistency_score"].values.copy()
    consistency = np.where(
        df["episode_data_available"].values,
        cons_real,
        CADENCE_CONSISTENCY_FALLBACK,
    )

    # Source label
    source = np.where(df["episode_data_available"].values, "real", "fallback")

    # Formula — fully vectorised
    base              = 0.52
    duration_penalty  = (duration - 30) * 0.004
    consistency_bonus = (1 - np.clip(consistency / 12, 0, 1)) * 0.15
    effort_bonus      = np.clip(df["description_length"].values / 1000, 0, 0.10)
    explicit_adj      = np.where(df["explicit"].values, -0.04, 0.0)

    rate = base - duration_penalty + consistency_bonus + effort_bonus + explicit_adj
    rate = np.clip(rate, 0.18, 0.82)

    return (
        pd.Series(np.round(rate, 3), index=df.index),
        pd.Series(source, index=df.index),
    )


def compute_monetization_score(df):
    """Compute monetization_readiness_score (0–100).

    Fully vectorised. Weights reflect Spotify Partner Program thresholds:
        10,000 streamed hours/month  → proxied by maturity + completion
        2,000 unique listeners/month → proxied by recency + frequency
        12 published episodes        → captured in log_episodes

    Log normalisation uses dynamic min/max from the loaded dataset
    (not hardcoded constants from an earlier run).

    Weights:
        log_total_episodes  0.25
        est_completion_rate 0.20
        recency             0.20
        consistency         0.15
        frequency           0.12
        description effort  0.08
    """
    log_min = df["log_total_episodes"].min()
    log_max = df["log_total_episodes"].max()
    log_range = log_max - log_min if log_max > log_min else 1.0

    norm_log_episodes = (df["log_total_episodes"].values - log_min) / log_range
    norm_completion   = df["est_completion_rate"].values

    # For shows without real episode data, use neutral values
    # days_since_last_episode: fallback = 30 (moderately recent)
    # publishing_cadence_days: fallback = 14 (biweekly — neutral)
    days_since = np.where(
        df["episode_data_available"].values,
        df["days_since_last_episode"].values,
        30.0,
    )
    cadence = np.where(
        df["episode_data_available"].values,
        df["publishing_cadence_days"].values,
        14.0,
    )
    consistency = np.where(
        df["episode_data_available"].values,
        df["cadence_consistency_score"].values,
        CADENCE_CONSISTENCY_FALLBACK,
    )

    norm_recency     = 1 - np.clip(days_since / 60, 0, 1)
    norm_consistency = 1 - np.clip(consistency / 12, 0, 1)
    norm_frequency   = 1 - np.clip(cadence / 30, 0, 1)
    norm_effort      = np.clip(df["description_length"].values / 1200, 0, 1)

    score_raw = (
        0.25 * norm_log_episodes
        + 0.20 * norm_completion
        + 0.20 * norm_recency
        + 0.15 * norm_consistency
        + 0.12 * norm_frequency
        + 0.08 * norm_effort
    )

    score_stretched = 1.0 / (1.0 + np.exp(-8.0 * (score_raw - 0.50)))
    scores = np.clip(score_stretched * 100, 0, 100)
    return pd.Series(np.round(scores, 1), index=df.index)


def compute_monetization_tier(df):
    """Assign monetization_tier labels from score bins."""
    return pd.cut(
        df["monetization_readiness_score"],
        bins=[-1, 25, 50, 70, 85, 100],
        labels=["Pre-Monetization", "Building", "Approaching",
                "Near-Eligible", "Partner-Ready"],
    )


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------


def print_validation_report(df):
    """Comprehensive validation of the scored dataset."""
    print("\n" + "=" * 60)
    print("VALIDATION REPORT")
    print("=" * 60)

    # 1. Shape
    print(f"\n1. Final shape: {df.shape}")

    # 2. Null counts (computed cols only)
    print("\n2. Null counts — computed columns:")
    computed_cols = [
        "est_completion_rate", "est_completion_rate_source",
        "monetization_readiness_score", "monetization_tier",
    ]
    for col in computed_cols:
        print(f"   {col}: {df[col].isnull().sum()}")

    # 3. Episode data coverage
    ep_true  = int(df["episode_data_available"].sum())
    ep_false = int((~df["episode_data_available"]).sum())
    print(f"\n3. Episode data coverage:")
    print(f"   Real signals (episode_data_available=True):     {ep_true} "
          f"({ep_true / len(df) * 100:.1f}%)")
    print(f"   Fallback used (episode_data_available=False):   {ep_false} "
          f"({ep_false / len(df) * 100:.1f}%)")
    src_counts = df["est_completion_rate_source"].value_counts().to_dict()
    print(f"   est_completion_rate source: {src_counts}")

    # 4. Completion rate stats
    print("\n4. est_completion_rate stats:")
    cr = df["est_completion_rate"]
    print(f"   min={cr.min():.3f}, p25={np.percentile(cr, 25):.3f}, "
          f"median={np.percentile(cr, 50):.3f}, "
          f"p75={np.percentile(cr, 75):.3f}, max={cr.max():.3f}, "
          f"mean={cr.mean():.3f}")

    # 5. Score distribution
    print("\n5. monetization_readiness_score stats:")
    sc = df["monetization_readiness_score"]
    print(f"   min={sc.min():.1f}, p25={np.percentile(sc, 25):.1f}, "
          f"median={np.percentile(sc, 50):.1f}, "
          f"p75={np.percentile(sc, 75):.1f}, max={sc.max():.1f}, "
          f"mean={sc.mean():.1f}")

    # 6. Score histogram
    print("\n6. monetization_readiness_score histogram:")
    for lo in range(0, 100, 10):
        hi = lo + 9
        cnt = int(((sc >= lo) & (sc <= hi)).sum())
        bar = "█" * (cnt // 5)
        print(f"   {lo:>2d}-{hi:>2d}: {cnt:>4d}  {bar}")

    # 7. Tier distribution
    print("\n7. monetization_tier distribution:")
    tier_order = ["Pre-Monetization", "Building", "Approaching",
                  "Near-Eligible", "Partner-Ready"]
    tier_counts = df["monetization_tier"].value_counts()
    total = len(df)
    for tier in tier_order:
        cnt = tier_counts.get(tier, 0)
        pct = cnt / total * 100
        bar  = "█" * (cnt // 5)
        print(f"   {tier:<20s} {cnt:>4d} ({pct:5.1f}%)  {bar}")

    # 8. Category × Tier cross-tab
    print("\n8. Category × Tier cross-tab:")
    ct = pd.crosstab(df["category"], df["monetization_tier"])
    ct = ct.reindex(columns=tier_order, fill_value=0)
    print(ct.to_string())

    # 9. Sanity checks
    print("\n9. Sanity checks:")
    checks = {
        "No nulls in computed columns": all(
            df[c].isnull().sum() == 0 for c in computed_cols
        ),
        "monetization_readiness_score in [0, 100]": (
            sc.min() >= 0 and sc.max() <= 100
        ),
        "All tiers have >= 5 shows": all(
            tier_counts.get(t, 0) >= 5 for t in tier_order
        ),
        "est_completion_rate in [0.18, 0.82]": (
            cr.min() >= 0.18 and cr.max() <= 0.82
        ),
        "est_completion_rate_source only real/fallback": set(
            df["est_completion_rate_source"].unique()
        ).issubset({"real", "fallback"}),
    }
    for label, passed in checks.items():
        print(f"   [{'PASS' if passed else 'FAIL'}] {label}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("=== Loading processed dataset ===")
    df = pd.read_csv(INPUT_PATH, dtype={"show_id": str})
    print(f"Loaded {INPUT_PATH} — shape: {df.shape}")

    ep_true = int(df["episode_data_available"].sum())
    ep_false = int((~df["episode_data_available"]).sum())
    print(f"episode_data_available: True={ep_true}, False={ep_false}")

    print("\n=== Computing scores ===")

    print("  → est_completion_rate")
    df["est_completion_rate"], df["est_completion_rate_source"] = (
        compute_completion_rate(df)
    )

    print("  → monetization_readiness_score")
    df["monetization_readiness_score"] = compute_monetization_score(df)

    print("  → monetization_tier")
    df["monetization_tier"] = compute_monetization_tier(df)

    print_validation_report(df)

    # Save
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print("\nScore computation complete.")
    print(f"{len(df)} rows × {len(df.columns)} columns → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
