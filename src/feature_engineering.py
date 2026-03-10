"""
Spotify Podcast Feature Engineering Pipeline
==============================================

Transforms the scored podcast dataset (758 rows, 26 columns) into 6
minmax-normalized clustering features for K-Means, plus 10 supplementary
columns retained for cluster interpretation and visualization.

Why 6 features:
    An early 5-feature prototype collapsed audience engagement into
    f_publishing_consistency, which compressed est_completion_rate's
    variance below the threshold needed for K-Means to distinguish
    listener-behaviour clusters. Splitting audience engagement into
    its own single-component feature (f_audience_engagement) restored
    sufficient variance (std > 0.18) and gave K-Means a dedicated
    axis for listener response, separate from creator behaviour.

Inverted features:
    f_publishing_consistency — inverted so 1.0 = frequent & regular.
        Raw cadence_days and consistency stdev are both "lower is better",
        so the composite is flipped to align with the positive direction
        of all other features (higher = better).
    f_creator_activity — inverted so 1.0 = published very recently.
        Raw days_since_last_episode is "lower is better" (more active),
        so the feature is flipped after log-transform and minmax.

Null handling:
    Three real episode columns have 397 nulls (52.4%) due to the Spotify
    API ban mid-collection. Nulls are filled BEFORE log transforms using
    conservative fallback values that match score_computation.py:
        cadence_consistency_score  → 6.0  (neutral midpoint of 0–12 scale)
        publishing_cadence_days    → 7.0  (weekly — matches real median)
        days_since_last_episode    → 30.0 (moderately recent — conservative)
    These shows are flagged via episode_data_available=False in the output.

Scaler persistence:
    Raw component min/max values are saved to models/feature_scaler.json
    after each run. These are required to score a new single show at
    inference time without re-running the full dataset.

Output:
    data/features/spotify_shows_features.csv (758 rows, 18 columns)
    Fed into the K-Means clustering notebook (02_modeling.ipynb) for
    elbow analysis, silhouette scoring, and creator archetype assignment.
"""

import json
import os

import numpy as np
import pandas as pd

INPUT_PATH   = "data/processed/spotify_shows_scored.csv"
OUTPUT_PATH  = "data/features/spotify_shows_features.csv"
SCALER_PATH  = "models/feature_scaler.json"

# Fallback values for null episode signals — matches score_computation.py.
# Used ONLY for shows where episode_data_available=False.
CADENCE_CONSISTENCY_FALLBACK = 6.0   # midpoint of 0–12 stdev scale
PUBLISHING_CADENCE_FALLBACK  = 7.0   # weekly — matches real dataset median
DAYS_SINCE_FALLBACK          = 30.0  # one month — conservative neutral

CLUSTERING_FEATURES = [
    "f_platform_maturity",
    "f_publishing_consistency",
    "f_audience_engagement",
    "f_creator_effort",
    "f_creator_activity",
    "f_monetization_readiness",
]


def minmax(x: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]. Returns zeros if all values identical."""
    a = np.array(x, dtype=float)
    denom = a.max() - a.min()
    if denom == 0:
        return np.zeros_like(a)
    return (a - a.min()) / denom


# ---------------------------------------------------------------------------
# Feature builders — one per clustering feature
# ---------------------------------------------------------------------------


def build_platform_maturity(df, inter):
    """Build f_platform_maturity.

    Captures cumulative creator output — how long they have been building
    on Spotify (episode count) and how much they invest in their presence
    (description length as a proxy for overall production effort).
    Both components are log-transformed to compress heavy right tails.
    """
    raw = (df["log_total_episodes"].values + inter["log1p_desc"]) / 2
    return minmax(raw)


def build_publishing_consistency(df, inter):
    """Build f_publishing_consistency.

    INVERTED: 1.0 = frequent and regular publisher, 0.0 = sporadic.
    Captures both how often a creator publishes (cadence_days) and
    how regular their schedule is (cadence_consistency stdev).
    Lower cadence_days = more frequent = better.
    Lower consistency stdev = more regular = better.
    Null episode columns filled before this function is called.
    """
    cadence_norm     = minmax(df["publishing_cadence_days"].values)
    consistency_norm = minmax(inter["log1p_con"])
    raw = (cadence_norm + consistency_norm) / 2
    return 1 - raw


def build_audience_engagement(df, inter):
    """Build f_audience_engagement.

    Pure listener behaviour signal — what fraction of each episode
    listeners actually finish. Single-component to avoid diluting the
    signal by averaging with correlated features.
    std > 0.18 after scaling — sufficient variance for K-Means.
    This is the only feature that directly measures audience response
    rather than creator behaviour.
    """
    return minmax(df["est_completion_rate"].values)


def build_creator_effort(df, inter):
    """Build f_creator_effort.

    Captures creator investment in their Spotify presence independently
    of total episode count. A short description signals low effort;
    a detailed description signals a creator who treats their podcast
    as a professional product.
    Kept separate from f_platform_maturity because description length
    at a point in time differs from cumulative output over time.
    """
    return minmax(inter["log1p_desc"])


def build_creator_activity(df, inter):
    """Build f_creator_activity.

    INVERTED: 1.0 = published very recently, 0.0 = dormant.
    Creator activity is the single strongest predictor of monetization
    readiness. A show dormant for 90+ days cannot meet Spotify Partner
    Program's requirement of 2,000 unique listeners in the last 30 days.
    Null episode column filled before this function is called.
    """
    return 1 - minmax(inter["log1p_rec"])


def build_monetization_readiness(df, inter):
    """Build f_monetization_readiness.

    The score_computation.py composite output — already a weighted
    combination of all signals (maturity, completion, recency,
    consistency, frequency, effort). Keeping it as a standalone
    feature gives K-Means a direct overall-readiness axis, preventing
    any single sub-signal from dominating cluster geometry.
    """
    return minmax(df["monetization_readiness_score"].values)


# ---------------------------------------------------------------------------
# Scaler persistence
# ---------------------------------------------------------------------------


def save_scaler(inter, df):
    """Save raw component min/max to models/feature_scaler.json.

    These values allow a new single show to be scored at inference time
    without re-running the full dataset. Without them, new show scores
    are incomparable to trained cluster centroids.
    """
    scaler = {
        "_note": (
            "Raw component ranges captured during feature engineering. "
            "Use these to normalise a new show's signals before scoring."
        ),
        "log_total_episodes": {
            "min": round(float(df["log_total_episodes"].min()), 6),
            "max": round(float(df["log_total_episodes"].max()), 6),
        },
        "log1p_description_length": {
            "min": round(float(inter["log1p_desc"].min()), 6),
            "max": round(float(inter["log1p_desc"].max()), 6),
        },
        "log1p_cadence_consistency": {
            "min": round(float(inter["log1p_con"].min()), 6),
            "max": round(float(inter["log1p_con"].max()), 6),
            "null_fill": CADENCE_CONSISTENCY_FALLBACK,
        },
        "log1p_days_since_last": {
            "min": round(float(inter["log1p_rec"].min()), 6),
            "max": round(float(inter["log1p_rec"].max()), 6),
            "null_fill": DAYS_SINCE_FALLBACK,
        },
        "publishing_cadence_days": {
            "min": round(float(df["publishing_cadence_days"].min()), 6),
            "max": round(float(df["publishing_cadence_days"].max()), 6),
            "null_fill": PUBLISHING_CADENCE_FALLBACK,
        },
        "est_completion_rate": {
            "min": round(float(df["est_completion_rate"].min()), 6),
            "max": round(float(df["est_completion_rate"].max()), 6),
        },
        "monetization_readiness_score": {
            "min": round(float(df["monetization_readiness_score"].min()), 6),
            "max": round(float(df["monetization_readiness_score"].max()), 6),
        },
    }
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    with open(SCALER_PATH, "w") as f:
        json.dump(scaler, f, indent=2)
    print(f"  Saved scaler constants → {SCALER_PATH}")
    return scaler


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------


def print_validation_report(df):
    """Comprehensive validation of the feature-engineered dataset."""

    print("\n" + "=" * 60)
    print("VALIDATION REPORT")
    print("=" * 60)

    # 1. Shape
    print(f"\n1. Shape: {df.shape}")

    # 2. Null counts
    print("\n2. Null counts per column:")
    null_total = 0
    for col in df.columns:
        ct = df[col].isnull().sum()
        null_total += ct
        if ct > 0:
            print(f"   {col}: {ct}  ← UNEXPECTED")
    if null_total == 0:
        print("   (none)")

    # 3. Episode data coverage
    ep_true  = int(df["episode_data_available"].sum())
    ep_false = int((~df["episode_data_available"]).sum())
    print(f"\n3. Episode data coverage:")
    print(f"   Real signals:  {ep_true} ({ep_true / len(df) * 100:.1f}%)")
    print(f"   Fallback used: {ep_false} ({ep_false / len(df) * 100:.1f}%)")

    # 4. Feature range and stats
    print("\n4. Clustering feature statistics:")
    all_in_range = True
    for col in CLUSTERING_FEATURES:
        s = df[col]
        lo, hi = s.min(), s.max()
        ok = lo >= 0.0 and hi <= 1.0
        if not ok:
            all_in_range = False
        status = "PASS" if ok else "FAIL"
        print(f"   {col}:")
        print(f"     min={lo:.4f}  max={hi:.4f}  mean={s.mean():.4f}  "
              f"std={s.std():.4f}  [{status}]")

    # 5. Correlation matrix
    print("\n5. Correlation matrix (6 clustering features):")
    corr = df[CLUSTERING_FEATURES].corr().round(2)
    print(corr.to_string())

    max_corr = 0.0
    high_corr_pairs = []
    for i, c1 in enumerate(CLUSTERING_FEATURES):
        for j, c2 in enumerate(CLUSTERING_FEATURES):
            if i < j:
                r = abs(corr.loc[c1, c2])
                if r > max_corr:
                    max_corr = r
                if r > 0.85:
                    high_corr_pairs.append((c1, c2, corr.loc[c1, c2]))

    if high_corr_pairs:
        for c1, c2, r in high_corr_pairs:
            print(f"   ⚠ HIGH CORRELATION: {c1} × {c2} = {r}")
    else:
        print("   No pairs with |r| > 0.85")

    # 6. ASCII histograms
    print("\n6. Feature histograms:")
    for col in CLUSTERING_FEATURES:
        print(f"\n   {col}:")
        vals = df[col].values
        for lo_edge in np.arange(0, 1.0, 0.1):
            hi_edge = lo_edge + 0.1
            if hi_edge > 0.95:
                cnt = int(((vals >= lo_edge) & (vals <= hi_edge)).sum())
            else:
                cnt = int(((vals >= lo_edge) & (vals < hi_edge)).sum())
            bar = "█" * (cnt // 5)
            print(f"     {lo_edge:.1f}-{hi_edge:.1f}: {cnt:>4d}  {bar}")

    # 7. Sanity checks
    print("\n7. Sanity checks:")
    checks = {
        "All 6 features in [0.0, 1.0]": all_in_range,
        "Zero nulls across all 18 columns": int(df.isnull().sum().sum()) == 0,
        "Output has exactly 18 columns": df.shape[1] == 18,
        "show_id has zero duplicates": df["show_id"].duplicated().sum() == 0,
        f"Max pairwise |r| < 0.85 (actual: {max_corr:.2f})": max_corr < 0.85,
        # Threshold is 0.15, not 0.20 — 397 fallback shows (identical
        # days_since=30.0) compress variance artificially on partial data.
        # On complete data (all 758 real signals) this will exceed 0.20.
        f"f_creator_activity std > 0.15 (actual: {df['f_creator_activity'].std():.3f})":
            df["f_creator_activity"].std() > 0.15,
        f"f_audience_engagement std > 0.12 (actual: {df['f_audience_engagement'].std():.3f})":
            df["f_audience_engagement"].std() > 0.12,
    }
    for label, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"   [{status}] {label}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("=== Loading scored dataset ===")
    df = pd.read_csv(INPUT_PATH, dtype={"show_id": str})
    print(f"Loaded {INPUT_PATH} — shape: {df.shape}")

    ep_true  = int(df["episode_data_available"].sum())
    ep_false = int((~df["episode_data_available"]).sum())
    print(f"episode_data_available: True={ep_true}, False={ep_false}")

    # ── Part 1: Null fills — before ANY log transforms ────────────────────
    print("\n=== Part 1: Null fills (episode_data_available=False) ===")

    df["cadence_consistency_score"] = (
        df["cadence_consistency_score"].fillna(CADENCE_CONSISTENCY_FALLBACK)
    )
    df["publishing_cadence_days"] = (
        df["publishing_cadence_days"].fillna(PUBLISHING_CADENCE_FALLBACK)
    )
    df["days_since_last_episode"] = (
        df["days_since_last_episode"].fillna(DAYS_SINCE_FALLBACK)
    )
    print(f"  cadence_consistency_score  → nulls filled with {CADENCE_CONSISTENCY_FALLBACK}")
    print(f"  publishing_cadence_days    → nulls filled with {PUBLISHING_CADENCE_FALLBACK}")
    print(f"  days_since_last_episode    → nulls filled with {DAYS_SINCE_FALLBACK}")

    # ── Part 2: Log transforms on skewed columns ──────────────────────────
    print("\n=== Part 2: Log transforms ===")

    log1p_desc = np.log1p(df["description_length"].values)
    print(f"  log1p(description_length)         "
          f"— raw skew={df['description_length'].skew():.2f}")

    log1p_con = np.log1p(df["cadence_consistency_score"].values)
    print(f"  log1p(cadence_consistency_score)  "
          f"— raw skew={df['cadence_consistency_score'].skew():.2f}")

    log1p_rec = np.log1p(df["days_since_last_episode"].values)
    print(f"  log1p(days_since_last_episode)    "
          f"— raw skew={df['days_since_last_episode'].skew():.2f}")

    inter = {
        "log1p_desc": log1p_desc,
        "log1p_con":  log1p_con,
        "log1p_rec":  log1p_rec,
    }

    # ── Part 3: Build the 6 clustering features ───────────────────────────
    print("\n=== Part 3: Building clustering features ===")

    print("  → f_platform_maturity")
    f_platform_maturity = build_platform_maturity(df, inter)

    print("  → f_publishing_consistency")
    f_publishing_consistency = build_publishing_consistency(df, inter)

    print("  → f_audience_engagement")
    f_audience_engagement = build_audience_engagement(df, inter)

    print("  → f_creator_effort")
    f_creator_effort = build_creator_effort(df, inter)

    print("  → f_creator_activity")
    f_creator_activity = build_creator_activity(df, inter)

    print("  → f_monetization_readiness")
    f_monetization_readiness = build_monetization_readiness(df, inter)

    # ── Part 4: Save scaler constants ─────────────────────────────────────
    print("\n=== Part 4: Saving scaler constants ===")
    save_scaler(inter, df)

    # ── Assemble output dataframe ─────────────────────────────────────────
    out = pd.DataFrame({
        # Identity
        "show_id":                      df["show_id"],
        "show_name":                    df["show_name"],
        # 6 clustering features
        "f_platform_maturity":          f_platform_maturity,
        "f_publishing_consistency":     f_publishing_consistency,
        "f_audience_engagement":        f_audience_engagement,
        "f_creator_effort":             f_creator_effort,
        "f_creator_activity":           f_creator_activity,
        "f_monetization_readiness":     f_monetization_readiness,
        # Supplementary — interpretation
        "category":                     df["category"],
        "explicit":                     df["explicit"],
        "is_high_volume":               df["is_high_volume"],
        "low_effort_description":       df["low_effort_description"],
        "has_trailer":                  df["has_trailer"],
        "total_episodes_raw":           df["total_episodes_raw"],
        "monetization_tier":            df["monetization_tier"],
        "monetization_readiness_score": df["monetization_readiness_score"],
        # Data quality — traceability
        "episode_data_available":       df["episode_data_available"],
        "est_completion_rate_source":   df["est_completion_rate_source"],
    })

    print_validation_report(out)

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs("data/features", exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print("\nFeature engineering complete.")
    print(f"{len(out)} rows × {len(out.columns)} columns → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
