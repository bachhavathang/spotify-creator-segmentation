"""
Spotify Podcast Creator Segmentation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A data science pipeline for analyzing podcast creator behavior and
identifying monetization readiness archetypes using Spotify API data
and unsupervised machine learning.

Pipeline order:
    1. data_collection    — Spotify API integration and raw data retrieval
    2. data_processing    — Data cleaning, merging, and feature preparation
    3. score_computation  — Monetization readiness scoring and tier assignment
    4. feature_engineering — Feature scaling and K-Means input preparation
    5. modeling           — K-Means clustering and archetype assignment

Enrichment (parallel, optional):
    - kaggle_enrichment   — Audience signal enrichment from Kaggle reviews dataset
    - audience_enrichment — Podchaser API audience ratings and review counts
"""

__version__ = "2.0.0"
__author__  = "Data Science Portfolio"
