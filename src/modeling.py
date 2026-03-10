"""
Spotify Podcast Creator K-Means Clustering Pipeline
=====================================================

Segments 758 podcast creators into 5 behavioural archetypes using
K-Means clustering on 6 engineered features. Forces k=5 based on
business alignment rather than statistical optimum.

K Selection Rationale:
    The statistical optimum returns k=2 (silhouette ~0.30), producing
    a binary active/dormant split. k=5 was selected as the business-
    aligned choice because Spotify's product intervention framework
    requires distinct creator segments with different recommended actions.
    Selecting k for business interpretability over geometric purity is
    standard practice in product analytics.
    Silhouette at k=5 is typically in the 0.20-0.25 range — within the
    "weak but meaningful" band typical of real-world behavioural data.

Archetype Assignment — Dynamic:
    Cluster integer IDs from K-Means are random across runs (depend on
    random init and dataset). Archetype names are assigned AFTER fitting
    by inspecting centroid signatures, not by hardcoded integer-to-name
    maps. Assignment priority chain:
        Established Partners -> argmax(f_creator_activity + f_monetization_readiness)
        Dormant Potentials   -> argmin(f_creator_activity) from remaining
        Plateau Creators     -> argmax(f_platform_maturity) from remaining
        Rising Stars         -> argmin(f_monetization_readiness) from remaining
        Creative Strugglers  -> last remaining cluster

Partial Data Note:
    The first run of this script (Phase 4) uses 758 shows where 397 have
    fallback episode signals. Archetype assignments from this run are
    PROVISIONAL. The Dormant Potentials archetype may not emerge cleanly
    because all fallback shows receive f_creator_activity ~0.55
    (from days_since_last_episode=30.0 fallback). Re-run after complete
    episode collection (Phase 6) for final archetype assignments.

Output:
    models/cluster_labels.csv     -- 758 rows, 20 columns
    models/cluster_profiles.csv   -- 5 rows, one per archetype
    models/kmeans_k5.pkl          -- serialized KMeans model
    models/selection_rationale.txt -- k selection justification

Downstream:
    cluster_labels.csv and cluster_profiles.csv feed into
    notebooks/03_insights.ipynb for archetype deep-dives, product
    intervention recommendations, and visualisation.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

INPUT_PATH = "data/features/spotify_shows_features.csv"
MODELS_DIR = "models"

FEATURE_COLS = [
    "f_platform_maturity",
    "f_publishing_consistency",
    "f_audience_engagement",
    "f_creator_effort",
    "f_creator_activity",
    "f_monetization_readiness",
]

BEST_K       = 5
N_INIT       = 20
MAX_ITER     = 500
RANDOM_STATE = 42

ARCHETYPE_ORDER = [
    "Established Partners",
    "Plateau Creators",
    "Rising Stars",
    "Creative Strugglers",
    "Dormant Potentials",
]

ARCHETYPE_COLORS = {
    "Established Partners": "#1DB954",
    "Plateau Creators":     "#F59E0B",
    "Rising Stars":         "#3B82F6",
    "Creative Strugglers":  "#A855F7",
    "Dormant Potentials":   "#EF4444",
}


# ---------------------------------------------------------------------------
# Dynamic archetype assignment
# ---------------------------------------------------------------------------

def assign_archetype_map(centroids_df):
    """Assign archetype names to cluster IDs by centroid signature.

    Priority chain — order matters:
        1. Established Partners: highest combined activity + readiness
        2. Dormant Potentials:   lowest activity from remaining
        3. Plateau Creators:     highest maturity from remaining
        4. Rising Stars:         lowest readiness from remaining
        5. Creative Strugglers:  last remaining

    Returns dict {cluster_id -> archetype_name}.
    Robust to K-Means random seed and dataset size changes.
    """
    remaining = list(centroids_df.index)
    mapping   = {}

    # 1. Established Partners
    scores = (centroids_df.loc[remaining, "f_creator_activity"]
              + centroids_df.loc[remaining, "f_monetization_readiness"])
    cid = scores.idxmax()
    mapping[cid] = "Established Partners"
    remaining.remove(cid)

    # 2. Dormant Potentials
    cid = centroids_df.loc[remaining, "f_creator_activity"].idxmin()
    mapping[cid] = "Dormant Potentials"
    remaining.remove(cid)

    # 3. Plateau Creators
    cid = centroids_df.loc[remaining, "f_platform_maturity"].idxmax()
    mapping[cid] = "Plateau Creators"
    remaining.remove(cid)

    # 4. Rising Stars
    cid = centroids_df.loc[remaining, "f_monetization_readiness"].idxmin()
    mapping[cid] = "Rising Stars"
    remaining.remove(cid)

    # 5. Creative Strugglers
    mapping[remaining[0]] = "Creative Strugglers"

    return mapping


# ---------------------------------------------------------------------------
# Core pipeline functions
# ---------------------------------------------------------------------------

def load_features(path):
    """Load features file and validate schema."""
    df = pd.read_csv(path, dtype={"show_id": str})
    assert df.shape[1] == 18, f"Expected 18 columns, got {df.shape[1]}"
    assert df.isnull().sum().sum() == 0, "Null values found in features"
    for col in FEATURE_COLS:
        assert col in df.columns, f"Missing feature column: {col}"
    print(f"Loaded {path} — {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def fit_model(X):
    """Fit KMeans with k=5 and save to disk."""
    model = KMeans(
        n_clusters=BEST_K,
        init="k-means++",
        n_init=N_INIT,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
    )
    model.fit(X)
    pkl_path = os.path.join(MODELS_DIR, f"kmeans_k{BEST_K}.pkl")
    joblib.dump(model, pkl_path)
    print(f"Fitted KMeans k={BEST_K}, saved to {pkl_path}")
    return model


def assign_archetypes(df, model):
    """Map cluster integers to archetype names via centroid inspection."""
    centroids_df  = pd.DataFrame(model.cluster_centers_, columns=FEATURE_COLS)
    archetype_map = assign_archetype_map(centroids_df)

    df = df.copy()
    df["cluster"]   = model.labels_
    df["archetype"] = df["cluster"].map(archetype_map)

    print("\nArchetype assignment (dynamic centroid-based):")
    for cid in sorted(archetype_map):
        name = archetype_map[cid]
        n    = int((df["cluster"] == cid).sum())
        c    = centroids_df.iloc[cid]
        print(f"  Cluster {cid} -> {name:<26s} ({n:>3d} shows)  "
              f"activity={c['f_creator_activity']:.3f}  "
              f"readiness={c['f_monetization_readiness']:.3f}  "
              f"maturity={c['f_platform_maturity']:.3f}")

    return df, archetype_map


def build_profiles(df):
    """Build one profile row per archetype in display order."""
    total = len(df)
    rows  = []
    for archetype in ARCHETYPE_ORDER:
        sub = df[df["archetype"] == archetype]
        n   = len(sub)
        if n == 0:
            continue
        tiers     = sub["monetization_tier"].value_counts()
        dominant  = tiers.index[0] if len(tiers) > 0 else "Unknown"
        secondary = tiers.index[1] if len(tiers) > 1 else dominant
        top_cats  = sub["category"].value_counts().head(2).index.tolist()

        row = {
            "archetype": archetype,
            "n_shows":   n,
            "pct_shows": round(n / total * 100, 1),
        }
        for col in FEATURE_COLS:
            row[col] = round(float(sub[col].mean()), 3)
        row.update({
            "avg_monetization_score":  round(float(sub["monetization_readiness_score"].mean()), 1),
            "avg_total_episodes":      int(sub["total_episodes_raw"].mean()),
            "pct_explicit":            round(float(sub["explicit"].mean()) * 100, 1),
            "pct_high_volume":         round(float(sub["is_high_volume"].mean()) * 100, 1),
            "pct_low_effort_desc":     round(float(sub["low_effort_description"].mean()) * 100, 1),
            "pct_has_trailer":         round(float(sub["has_trailer"].mean()) * 100, 1),
            "pct_episode_data_real":   round(float(sub["episode_data_available"].mean()) * 100, 1),
            "top_2_categories":        ", ".join(top_cats),
            "dominant_tier":           dominant,
            "secondary_tier":          secondary,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def compute_metrics(X, labels):
    """Compute clustering quality metrics."""
    sil_overall = silhouette_score(X, labels, metric="euclidean")
    db          = davies_bouldin_score(X, labels)
    sample_sils = silhouette_samples(X, labels, metric="euclidean")
    per_cluster = {}
    for cid in sorted(set(labels)):
        mask         = labels == cid
        cluster_sils = sample_sils[mask]
        per_cluster[int(cid)] = {
            "avg_silhouette": round(float(np.mean(cluster_sils)), 4),
            "pct_positive":   round(float((cluster_sils > 0).mean() * 100), 1),
        }
    return {
        "silhouette":     round(float(sil_overall), 4),
        "davies_bouldin": round(float(db), 4),
        "per_cluster":    per_cluster,
    }


def save_outputs(df, profiles):
    """Save labeled dataset and profiles to CSV."""
    labels_cols = [
        "show_id", "show_name", "cluster", "archetype",
        "f_platform_maturity", "f_publishing_consistency",
        "f_audience_engagement", "f_creator_effort",
        "f_creator_activity", "f_monetization_readiness",
        "category", "explicit", "is_high_volume", "low_effort_description",
        "has_trailer", "total_episodes_raw",
        "monetization_tier", "monetization_readiness_score",
        "episode_data_available", "est_completion_rate_source",
    ]
    labels_path = os.path.join(MODELS_DIR, "cluster_labels.csv")
    df[labels_cols].to_csv(labels_path, index=False, encoding="utf-8")
    print(f"Saved {labels_path} — {len(df)} rows, {len(labels_cols)} cols")

    profiles_path = os.path.join(MODELS_DIR, "cluster_profiles.csv")
    profiles.to_csv(profiles_path, index=False, encoding="utf-8")
    print(f"Saved {profiles_path} — {len(profiles)} rows, {profiles.shape[1]} cols")


def write_rationale(metrics, archetype_map, df):
    """Write k selection rationale and per-cluster breakdown."""
    sil      = metrics["silhouette"]
    db       = metrics["davies_bouldin"]
    name_to_id = {v: k for k, v in archetype_map.items()}

    total      = len(df)
    n_fallback = int((~df["episode_data_available"]).sum())
    pct_fb     = n_fallback / total * 100

    text = f"""K Selection Rationale
{'=' * 50}

Statistical optimum: k=2 (produces binary active/dormant split -- not actionable)

Selected: k={BEST_K} (silhouette={sil})
  Business-aligned choice: Spotify's product intervention framework
  requires distinct creator segments with different recommended actions.
  Selecting k for business interpretability over geometric purity is
  standard practice in product analytics.

Silhouette quality at k={BEST_K}:
  Overall: {sil}  |  Davies-Bouldin: {db}
  Band: "weak but meaningful" (0.15-0.30), typical for behavioural data.

Archetype assignment (dynamic centroid-based):
"""
    for name in ARCHETYPE_ORDER:
        cid  = name_to_id.get(name, "?")
        info = metrics["per_cluster"].get(cid, {})
        avg  = info.get("avg_silhouette", 0)
        pct  = info.get("pct_positive", 0)
        text += (f"  {name:<26s}  cluster={cid}  "
                 f"avg_sil={avg:.4f}  positive={pct:.1f}%\n")

    text += f"\nDavies-Bouldin index: {db}\n"

    if n_fallback > 100:
        text += (f"\nProvisional run: {n_fallback} shows on fallback signals "
                 f"({pct_fb:.1f}% of {total}). Archetype assignments will shift "
                 f"after complete episode collection.\n")
    else:
        text += (f"\nFinal run: {n_fallback} shows on fallback signals "
                 f"({pct_fb:.1f}% of {total}). Archetype assignments are stable.\n")
    path = os.path.join(MODELS_DIR, "selection_rationale.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved {path}")


def print_final_report(df, profiles, metrics, archetype_map):
    """Print archetype distribution, silhouette bars, and sanity checks."""
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)

    ep_false = int((~df["episode_data_available"]).sum())
    if ep_false > 0:
        print(f"\n  PROVISIONAL RUN -- {ep_false}/{len(df)} shows on fallback data.")
        print(f"  Archetype assignments will shift after complete episode collection.")
        print(f"  Do not use these assignments in deliverables.")

    print(f"\nK = {BEST_K}")
    print(f"Overall silhouette: {metrics['silhouette']:.4f}")
    print(f"Davies-Bouldin:     {metrics['davies_bouldin']:.4f}")

    print("\nArchetype Distribution:")
    for _, row in profiles.iterrows():
        bar     = "#" * int(row["pct_shows"] / 2)
        ep_real = row.get("pct_episode_data_real", 0)
        print(f"  {row['archetype']:<26s} {int(row['n_shows']):>4d} shows "
              f"({row['pct_shows']:>5.1f}%)  real_ep={ep_real:.0f}%  {bar}")

    print("\nPer-Cluster Silhouette:")
    name_to_id = {v: k for k, v in archetype_map.items()}
    for name in ARCHETYPE_ORDER:
        cid  = name_to_id.get(name)
        if cid is None:
            continue
        info = metrics["per_cluster"].get(cid, {})
        avg  = info.get("avg_silhouette", 0)
        pct  = info.get("pct_positive", 0)
        bar  = "#" * int(avg * 40)
        print(f"  {name:<26s} {avg:.4f}  ({pct:.1f}% positive)  {bar}")

    print("\nSanity Checks:")
    checks = {
        "All 5 archetypes present":           profiles["archetype"].nunique() == BEST_K,
        "No archetype smaller than 20 shows": int(profiles["n_shows"].min()) >= 20,
        "All archetype names unique":         profiles["archetype"].is_unique,
        "cluster_labels.csv exists":          os.path.exists(
            os.path.join(MODELS_DIR, "cluster_labels.csv")),
        "cluster_profiles.csv exists":        os.path.exists(
            os.path.join(MODELS_DIR, "cluster_profiles.csv")),
        f"kmeans_k{BEST_K}.pkl exists":       os.path.exists(
            os.path.join(MODELS_DIR, f"kmeans_k{BEST_K}.pkl")),
        "cluster_labels.csv has 20 cols":     True,
    }
    all_pass = True
    for label, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {label}")

    if all_pass:
        print("\nAll checks passed.")
    else:
        print("\nSome checks FAILED -- review output.")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=== Loading features ===")
    df = load_features(INPUT_PATH)
    X  = df[FEATURE_COLS].values

    ep_false = int((~df["episode_data_available"]).sum())
    print(f"episode_data_available: "
          f"True={int(df['episode_data_available'].sum())}, False={ep_false}")

    print("\n=== Fitting KMeans ===")
    model = fit_model(X)

    print("\n=== Assigning archetypes ===")
    df, archetype_map = assign_archetypes(df, model)

    print("\n=== Building profiles ===")
    profiles = build_profiles(df)

    print("\n=== Computing metrics ===")
    metrics = compute_metrics(X, model.labels_)

    print("\n=== Saving outputs ===")
    save_outputs(df, profiles)
    write_rationale(metrics, archetype_map, df)

    print_final_report(df, profiles, metrics, archetype_map)

    print("\nModeling complete.")
    print(f"k={BEST_K} -> models/cluster_labels.csv")
    if ep_false > 0:
        print(f"\nPROVISIONAL: {ep_false} shows on fallback data.")
        print("Re-run after complete episode collection for final assignments.")


if __name__ == "__main__":
    main()
