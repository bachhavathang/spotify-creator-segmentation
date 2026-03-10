#  Creator Monetisation Segmentation Engine

**Unsupervised ML pipeline that segments 758 Spotify podcast creators into five monetisation archetypes to guide Spotify's Partner Program product strategy.**

---

## The Business Problem

Spotify's Partner Program pays creators based on listener engagement — but the platform treats all ineligible creators the same way. A show that published 400 episodes and stopped is not the same problem as a new show that is growing fast. This project asks: *what distinct creator types actually exist, and what does the platform owe each of them?*

---

## What This Project Does

- Collects live podcast metadata from the Spotify Web API across 10 categories
- Builds a 6-feature behavioural signal matrix from real episode data
- Scores every show on a 0–100 monetisation readiness scale
- Segments creators into 5 archetypes using K-Means clustering (k=5)
- Generates targeted product intervention recommendations per archetype
- Enriches with audience response signals from the Kaggle Podcast Reviews dataset

---

## Results

| Archetype | n | % | Avg Score | Priority |
|:---|:---:|:---:|:---:|:---|
| Established Partners | 254 | 33.5% | 89 | Retention |
| Creative Strugglers | 144 | 19.0% | 77 | Consistency coaching |
| Plateau Creators | 123 | 16.2% | 73 | Re-engagement |
| Dormant Potentials | 124 | 16.4% | 21 | Churn prevention |
| Rising Stars | 113 | 14.9% | 52 | Acceleration |

**Clustering quality:** Silhouette = 0.2515, Davies-Bouldin = 1.349 — within the normal band for behavioural data. k=5 selected over the geometric optimum (k=2) because a binary active/dormant split is not actionable for product decisions.

**Key finding:** Creator activity is the single largest barrier to monetisation (r=0.776 with readiness). 124 Dormant Potentials have 64.5% in Pre-Monetization tier — they will churn silently without intervention. 113 Rising Stars sit at only 4.4% Near-Eligible despite strong publishing intent.

---

## Pipeline

```
data_collection.py      → 792 shows via Spotify Web API (10 categories, ~80/each)
data_processing.py      → 758 shows × 22 cols after quality filtering
score_computation.py    → 758 shows × 26 cols, scores 5–96, 91.7% real episode data
feature_engineering.py  → 758 shows × 6 normalised features [0,1]
modeling.py             → K-Means k=5, dynamic centroid-based archetype assignment
kaggle_enrichment.py    → 169/758 matched (22.3%) with audience review signals
```

Run `check_pipeline.py` to validate end-to-end: **27 checks, 0 failures.**

---

## Notebooks

| Notebook | Purpose |
|:---|:---|
| `01_eda.ipynb` | Raw data story — collection coverage, episode volume, category distributions, outlier analysis |
| `02_modeling.ipynb` | K-selection paper trail — elbow curve, silhouette scores k=2–8, per-cluster quality |
| `03_insights.ipynb` | Business deliverable — archetype fingerprints, tier breakdowns, intervention recommendations |

---

## Features

| Feature | Signal | Source |
|:---|:---|:---|
| `f_platform_maturity` | Episode count × effort proxy | Spotify API |
| `f_publishing_consistency` | Cadence regularity | Spotify API episode data |
| `f_audience_engagement` | Completion rate proxy | Spotify API episode data |
| `f_creator_effort` | Description quality + trailer presence | Spotify API |
| `f_creator_activity` | Recency of publishing | Spotify API episode data |
| `f_monetization_readiness` | Composite eligibility signal | Derived |

63 shows (8.3%) use category-median fallback values where episode data was unavailable via the API.

---

## Setup

```bash
git clone https://github.com/<your-username>/spotify-creator-segmentation
cd spotify-creator-segmentation
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
```

Get credentials free at [developer.spotify.com](https://developer.spotify.com/dashboard).

Run the full pipeline:

```bash
python src/data_collection.py
python src/data_processing.py
python src/score_computation.py
python src/feature_engineering.py
python src/modeling.py
python src/kaggle_enrichment.py
python check_pipeline.py
```

Then open the notebooks in order.

---

## Project Structure

```
spotify-creator-segmentation/
├── src/
│   ├── data_collection.py
│   ├── data_processing.py
│   ├── score_computation.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   └── kaggle_enrichment.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_modeling.ipynb
│   ├── 03_insights.ipynb
│   └── figures/
├── models/
│   ├── kmeans_k5.pkl
│   ├── cluster_labels.csv
│   ├── cluster_profiles.csv
│   └── selection_rationale.txt
├── data/
│   ├── raw/
│   └── processed/
├── check_pipeline.py
├── requirements.txt
└── README.md
```

---

## Limitations

- Listener count unavailable via Spotify's public API — audience size proxied through episode volume and platform maturity signals
- 63 shows (8.3%) use category-median fallback values for episode signals
- English-language shows only; publishing cadence norms vary by market
- Kaggle audience enrichment covers 22.3% of shows — used for annotation, not modelling
- Score tier boundaries (e.g. Partner-Ready: 85–96) are analytically defined thresholds, not calibrated to Spotify's actual programme budget or conversion rates; in a production setting these would be set against financial constraints

---

## Stack

Python · Spotipy · pandas · scikit-learn · matplotlib · seaborn · Jupyter
