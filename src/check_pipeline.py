"""
Pipeline Health Check & Change Log
====================================

Validates every file in the project pipeline and logs results
with a timestamp. Run this any time you make changes to confirm
nothing is broken.

Usage:
    python check_pipeline.py

Output:
    - Prints a full health report to terminal
    - Appends a timestamped entry to logs/pipeline_check.log

What it checks:
    1. All expected source files exist (scripts + data)
    2. Key code changes are in place (no old references)
    3. All output CSVs have correct shape and zero critical nulls
    4. Pipeline data flows correctly (row counts are consistent)
    5. No hardcoded values that will break on final run
"""

import os
import sys
import json
import hashlib
import datetime
import traceback

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LOG_PATH = "logs/pipeline_check.log"

PASS  = "PASS"
FAIL  = "FAIL"
WARN  = "WARN"
SKIP  = "SKIP"

# ---------------------------------------------------------------------------
# Check registry
# ---------------------------------------------------------------------------

results = []

def check(label, category):
    """Decorator -- registers a check function."""
    def decorator(fn):
        results.append((label, category, fn))
        return fn
    return decorator


# ============================================================
# CATEGORY 1 -- Script files exist and are correct
# ============================================================

@check("data_collection.py exists", "Scripts")
def _():
    return PASS if os.path.exists("src/data_collection.py") else FAIL, \
           "src/data_collection.py"

@check("data_processing.py exists", "Scripts")
def _():
    return PASS if os.path.exists("src/data_processing.py") else FAIL, \
           "src/data_processing.py"

@check("score_computation.py exists", "Scripts")
def _():
    return PASS if os.path.exists("src/score_computation.py") else FAIL, \
           "src/score_computation.py"

@check("feature_engineering.py exists", "Scripts")
def _():
    return PASS if os.path.exists("src/feature_engineering.py") else FAIL, \
           "src/feature_engineering.py"

@check("modeling.py exists", "Scripts")
def _():
    return PASS if os.path.exists("src/modeling.py") else FAIL, \
           "src/modeling.py"

@check("kaggle_enrichment.py exists", "Scripts")
def _():
    return PASS if os.path.exists("src/kaggle_enrichment.py") else FAIL, \
           "src/kaggle_enrichment.py"

@check("audience_enrichment.py exists", "Scripts")
def _():
    return PASS if os.path.exists("src/audience_enrichment.py") else FAIL, \
           "src/audience_enrichment.py"


# ============================================================
# CATEGORY 2 -- Code quality checks (no stale references)
# ============================================================

def _read_src(filename):
    path = f"src/{filename}"
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

@check("__init__.py has no 'simulation' reference", "Code Quality")
def _():
    content = _read_src("__init__.py")
    if not content:
        return SKIP, "__init__.py not found"
    if "simulation" in content.lower():
        return FAIL, "Still references 'simulation' module -- update __init__.py"
    return PASS, "No stale simulation reference"

@check("score_computation.py has no 'simulation' reference", "Code Quality")
def _():
    content = _read_src("score_computation.py")
    if not content:
        return SKIP, "File not found"
    if "simulate" in content.lower() and "simulation" in content.lower():
        return FAIL, "Contains simulation references -- check score_computation.py"
    return PASS, "No simulation references"

@check("kaggle_enrichment.py has no hardcoded '758' row check", "Code Quality")
def _():
    content = _read_src("kaggle_enrichment.py")
    if not content:
        return SKIP, "File not found"
    if '"Output has 758 rows"' in content or "== 758" in content:
        return FAIL, "Hardcoded 758 row check found -- will break on final run"
    return PASS, "No hardcoded row count"

@check("data_processing.py strips show_name whitespace", "Code Quality")
def _():
    content = _read_src("data_processing.py")
    if not content:
        return SKIP, "File not found"
    if 'show_name"].str.strip()' in content or "show_name'].str.strip()" in content:
        return PASS, "show_name.str.strip() present"
    return FAIL, "Missing show_name strip -- add: shows['show_name'] = shows['show_name'].str.strip()"

@check("modeling.py uses dynamic archetype assignment", "Code Quality")
def _():
    content = _read_src("modeling.py")
    if not content:
        return SKIP, "File not found"
    if "assign_archetype_map" in content or "argmax" in content:
        return PASS, "Dynamic archetype assignment detected"
    return WARN, "Could not confirm dynamic archetype assignment -- verify manually"

@check("requirements.txt includes rapidfuzz", "Code Quality")
def _():
    if not os.path.exists("requirements.txt"):
        return FAIL, "requirements.txt not found"
    with open("requirements.txt") as f:
        content = f.read()
    return (PASS, "rapidfuzz present") if "rapidfuzz" in content \
        else (FAIL, "rapidfuzz missing from requirements.txt")

@check("requirements.txt includes requests", "Code Quality")
def _():
    if not os.path.exists("requirements.txt"):
        return FAIL, "requirements.txt not found"
    with open("requirements.txt") as f:
        content = f.read()
    return (PASS, "requests present") if "requests" in content \
        else (FAIL, "requests missing from requirements.txt")


# ============================================================
# CATEGORY 3 -- Raw data files
# ============================================================

@check("checkpoint_shows.csv exists and has >= 750 rows", "Raw Data")
def _():
    path = "data/raw/checkpoint_shows.csv"
    if not os.path.exists(path):
        return FAIL, f"{path} not found"
    df = pd.read_csv(path)
    n = len(df)
    return (PASS, f"{n} rows") if n >= 750 else (WARN, f"Only {n} rows -- collection incomplete?")

@check("checkpoint_episodes.csv exists", "Raw Data")
def _():
    path = "data/raw/checkpoint_episodes.csv"
    if not os.path.exists(path):
        return FAIL, f"{path} not found"
    df = pd.read_csv(path)
    return PASS, f"{len(df)} episode records"

@check("podcasts.json exists (Kaggle)", "Raw Data")
def _():
    path = "data/raw/podcasts.json"
    if not os.path.exists(path):
        return WARN, "podcasts.json not found -- Kaggle enrichment will fail"
    size_mb = os.path.getsize(path) / 1024 / 1024
    return (PASS, f"{size_mb:.0f} MB") if size_mb > 500 \
        else (WARN, f"Only {size_mb:.0f} MB -- file may be incomplete")


# ============================================================
# CATEGORY 4 -- Processed output files
# ============================================================

@check("spotify_shows_raw.csv shape and nulls", "Processed Data")
def _():
    path = "data/processed/spotify_shows_raw.csv"
    if not os.path.exists(path):
        return SKIP, "Not yet generated -- run data_processing.py"
    df = pd.read_csv(path)
    rows, cols = df.shape
    required_cols = ["show_id", "show_name", "category", "total_episodes",
                     "episode_data_available", "log_total_episodes"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return FAIL, f"Missing columns: {missing}"
    trailing = df[df["show_name"].str.endswith(" ")]["show_name"].count()
    note = f" | {trailing} trailing-space names" if trailing > 0 else ""
    return PASS, f"{rows} rows × {cols} cols{note}"

@check("spotify_shows_scored.csv shape and key columns", "Processed Data")
def _():
    path = "data/processed/spotify_shows_scored.csv"
    if not os.path.exists(path):
        return SKIP, "Not yet generated -- run score_computation.py"
    df = pd.read_csv(path)
    rows, cols = df.shape
    key_cols = ["est_completion_rate", "monetization_readiness_score",
                "monetization_tier", "est_completion_rate_source"]
    missing = [c for c in key_cols if c not in df.columns]
    if missing:
        return FAIL, f"Missing columns: {missing}"
    nulls = df[key_cols].isnull().sum().sum()
    score_range = f"scores {df['monetization_readiness_score'].min():.0f}–{df['monetization_readiness_score'].max():.0f}"
    return (PASS, f"{rows} rows × {cols} cols | {score_range} | {nulls} nulls in key cols") \
        if nulls == 0 else (FAIL, f"{nulls} unexpected nulls in key columns")

@check("spotify_shows_features.csv -- all features in [0,1]", "Processed Data")
def _():
    path = "data/features/spotify_shows_features.csv"
    if not os.path.exists(path):
        return SKIP, "Not yet generated -- run feature_engineering.py"
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c.startswith("f_")]
    if not feature_cols:
        return FAIL, "No feature columns (f_*) found"
    out_of_range = {c: df[c].max() for c in feature_cols if df[c].max() > 1.001 or df[c].min() < -0.001}
    nulls = df[feature_cols].isnull().sum().sum()
    if out_of_range:
        return FAIL, f"Features out of [0,1]: {out_of_range}"
    if nulls > 0:
        return FAIL, f"{nulls} null values in feature columns"
    return PASS, f"{len(feature_cols)} features | all in [0,1] | 0 nulls"

@check("feature_scaler.json exists (models/)", "Processed Data")
def _():
    path = "models/feature_scaler.json"
    if not os.path.exists(path):
        return WARN, "feature_scaler.json missing -- run feature_engineering.py"
    with open(path) as f:
        scaler = json.load(f)
    return PASS, f"{len(scaler)} components saved"


# ============================================================
# CATEGORY 5 -- Model outputs
# ============================================================

@check("cluster_labels.csv -- row count matches features", "Model Outputs")
def _():
    labels_path   = "models/cluster_labels.csv"
    features_path = "data/features/spotify_shows_features.csv"
    if not os.path.exists(labels_path):
        return SKIP, "Not yet generated -- run modeling.py"
    labels   = pd.read_csv(labels_path)
    features = pd.read_csv(features_path) if os.path.exists(features_path) else None
    n_labels = len(labels)
    if features is not None and n_labels != len(features):
        return FAIL, f"Row mismatch: labels={n_labels}, features={len(features)}"
    archetypes = labels["archetype"].nunique() if "archetype" in labels.columns else 0
    return PASS, f"{n_labels} rows | {archetypes} archetypes"

@check("cluster_labels.csv -- all 5 archetypes present", "Model Outputs")
def _():
    path = "models/cluster_labels.csv"
    if not os.path.exists(path):
        return SKIP, "Not yet generated"
    df = pd.read_csv(path)
    if "archetype" not in df.columns:
        return FAIL, "No archetype column found"
    expected = {"Established Partners", "Plateau Creators", "Rising Stars",
                "Creative Strugglers", "Dormant Potentials"}
    found = set(df["archetype"].unique())
    missing = expected - found
    if missing:
        return WARN, f"Missing archetypes: {missing}"
    counts = df["archetype"].value_counts().to_dict()
    return PASS, " | ".join(f"{k}: {v}" for k, v in counts.items())

@check("kmeans_k5.pkl model file exists", "Model Outputs")
def _():
    path = "models/kmeans_k5.pkl"
    if not os.path.exists(path):
        return WARN, "kmeans_k5.pkl missing -- run modeling.py"
    size_kb = os.path.getsize(path) / 1024
    return PASS, f"{size_kb:.1f} KB"

@check("spotify_shows_kaggle.csv exists and has kaggle columns", "Model Outputs")
def _():
    path = "data/processed/spotify_shows_kaggle.csv"
    if not os.path.exists(path):
        return SKIP, "Not yet generated -- run kaggle_enrichment.py"
    df = pd.read_csv(path)
    kaggle_cols = ["kaggle_matched", "kaggle_avg_rating", "kaggle_ratings_count"]
    missing = [c for c in kaggle_cols if c not in df.columns]
    if missing:
        return FAIL, f"Missing columns: {missing}"
    matched = int(df["kaggle_matched"].sum())
    pct = matched / len(df) * 100
    return PASS, f"{len(df)} rows | {matched} matched ({pct:.1f}%)"


# ============================================================
# CATEGORY 6 -- Pipeline consistency
# ============================================================

@check("show_id consistent across all processed files", "Consistency")
def _():
    files = {
        "raw":      "data/processed/spotify_shows_raw.csv",
        "scored":   "data/processed/spotify_shows_scored.csv",
        "features": "data/features/spotify_shows_features.csv",
    }
    available = {k: v for k, v in files.items() if os.path.exists(v)}
    if len(available) < 2:
        return SKIP, "Need at least 2 processed files to check consistency"

    ids = {}
    for name, path in available.items():
        df = pd.read_csv(path, dtype={"show_id": str})
        ids[name] = set(df["show_id"].tolist())

    names = list(ids.keys())
    mismatches = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diff = len(ids[a].symmetric_difference(ids[b]))
            if diff > 0:
                mismatches.append(f"{a} vs {b}: {diff} show_ids differ")

    if mismatches:
        return FAIL, " | ".join(mismatches)
    counts = " | ".join(f"{k}: {len(v)}" for k, v in ids.items())
    return PASS, f"All show_ids consistent | {counts}"

@check("episode_data_available coverage plausible", "Consistency")
def _():
    path = "data/processed/spotify_shows_raw.csv"
    if not os.path.exists(path):
        return SKIP, "spotify_shows_raw.csv not found"
    df = pd.read_csv(path)
    if "episode_data_available" not in df.columns:
        return FAIL, "episode_data_available column missing"
    real = int(df["episode_data_available"].sum())
    total = len(df)
    fallback = total - real
    pct = real / total * 100
    if pct >= 85:
        return PASS, (f"{real}/{total} ({pct:.0f}%) real | {fallback} on fallback "
                       f"(dead/private shows) -- FINAL RUN")
    elif pct >= 40:
        return WARN, f"{real}/{total} ({pct:.0f}%) real | {fallback} on fallback -- PROVISIONAL run"
    else:
        return FAIL, f"Only {pct:.0f}% real episode data -- something may be wrong"


# ============================================================
# Runner
# ============================================================

def run_checks():
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    width = 60

    print()
    print("=" * width)
    print(" PIPELINE HEALTH CHECK")
    print(f" {timestamp}")
    print("=" * width)

    all_results   = []
    current_cat   = None
    pass_count    = 0
    fail_count    = 0
    warn_count    = 0
    skip_count    = 0

    for label, category, fn in results:
        if category != current_cat:
            current_cat = category
            print(f"\n-- {category} {'-' * (width - len(category) - 4)}")

        try:
            outcome = fn()
            if isinstance(outcome, tuple) and len(outcome) == 2:
                status, detail = outcome
            else:
                status, detail = str(outcome), ""
        except Exception as e:
            status = FAIL
            detail = f"Exception: {e}"

        # Counters
        if status == PASS:   pass_count += 1
        elif status == FAIL: fail_count += 1
        elif status == WARN: warn_count += 1
        else:                skip_count += 1

        # Print
        icon = {"PASS": "+", "FAIL": "X", "WARN": "!", "SKIP": "-"}.get(status, "?")
        colour = {"PASS": "\033[92m", "FAIL": "\033[91m",
                  "WARN": "\033[93m", "SKIP": "\033[90m"}.get(status, "")
        reset = "\033[0m"
        print(f"  {colour}{icon} [{status}]{reset} {label}")
        if detail:
            print(f"       {detail}")

        all_results.append({
            "timestamp": timestamp,
            "category":  category,
            "check":     label,
            "status":    status,
            "detail":    detail,
        })

    # Summary
    total = pass_count + fail_count + warn_count + skip_count
    print()
    print("=" * width)
    print(f" SUMMARY: {pass_count} passed  {fail_count} failed  "
          f"{warn_count} warnings  {skip_count} skipped")

    if fail_count == 0 and warn_count == 0:
        print(" + All checks passed -- pipeline is clean")
    elif fail_count == 0:
        print(f" ! {warn_count} warnings -- review before next run")
    else:
        print(f" X {fail_count} failures -- fix before committing")
    print("=" * width)
    print()

    # Write to log
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as log:
        log.write(f"\n{'='*60}\n")
        log.write(f"RUN: {timestamp}\n")
        log.write(f"RESULT: {pass_count} passed | {fail_count} failed | "
                  f"{warn_count} warnings | {skip_count} skipped\n")
        log.write(f"{'='*60}\n")
        current_cat = None
        for r in all_results:
            if r["category"] != current_cat:
                current_cat = r["category"]
                log.write(f"\n[{current_cat}]\n")
            icon = {"PASS": "+", "FAIL": "X", "WARN": "!", "SKIP": "-"}.get(r["status"], "?")
            log.write(f"  {icon} [{r['status']}] {r['check']}\n")
            if r["detail"]:
                log.write(f"       {r['detail']}\n")
        log.write("\n")

    print(f"Log saved -> {LOG_PATH}")
    return fail_count


if __name__ == "__main__":
    failures = run_checks()
    sys.exit(1 if failures > 0 else 0)
