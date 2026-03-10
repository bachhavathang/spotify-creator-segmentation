**DATA SCIENCE  —  PORTFOLIO PROJECT**

**Understanding Spotify's Podcast Creator Base:**

**A Behavioural Segmentation Study**

*Translating creator behaviour into actionable product strategy through unsupervised machine learning*

| 576 Shows Analysed *10 categories · English-language* |  | 5 Creator Archetypes *Distinct behavioural segments* |  | 212 Near-Threshold Shows *36.8% within one tier of Partner eligibility* |
| :---: | :---- | :---: | :---- | :---: |

**01  —  PROBLEM STATEMENT**

# **Spotify's creator eligibility system answers the wrong question.**

The Spotify Creator Partner Program provides podcasters with access to monetisation tools — listener subscriptions, advertising revenue, and audience analytics. Eligibility is determined by a rules-based threshold model: minimum episode count, minimum publishing frequency, and minimum audience size. That model answers one question efficiently: does this creator qualify today?

It does not answer the questions that drive creator retention and platform growth: Why are creators not qualifying? Which creators are structurally close but behaviourally stalling? Which segments require fundamentally different interventions to reach the same outcome?

This project addresses that gap. Using publicly available Spotify API data, six behavioural features were engineered for 576 English-language podcast shows and clustered into five creator archetypes. Each archetype maps to a distinct product problem and a distinct product response.

| *"A great product strategy is opinionated, objective, operable, and obvious." — Deb Liu, former VP, Meta. This analysis was designed to produce exactly that: findings specific enough to be opinionated, grounded enough to be objective, scoped to what engineering can execute, and narrated to be obvious to a non-technical stakeholder.* |
| :---- |

**02  —  ANALYTICAL APPROACH**

# **Six features. One composite score. Five segments.**

Data collection used the Spotify Search and Shows APIs across 10 podcast categories. Six normalised behavioural features were engineered for each show, each designed to represent a distinct dimension of creator health:

* Platform Maturity — episode volume adjusted for description quality, capturing catalogue depth alongside content investment.

* Publishing Consistency — regularity of episode cadence, rewarding rhythm over volume.

* Audience Engagement — a proxy signal derived from metadata completeness and episode depth indicators.

* Creator Effort — a composite of description quality, title effort, and content markers.

* Creator Activity — recency of publishing, represented as a normalised inverse of days since the last episode.

* Monetisation Readiness — a weighted composite of all five signals, normalised to a 0–100 score.

K-Means clustering was applied to the normalised feature matrix. The statistical optimum by silhouette score was k=2 (score: 0.299), reflecting a genuine binary structure in the data — active creators versus inactive ones. However, silhouette scores across k=4 through k=7 were statistically negligible in difference (range: 0.003). Within that equivalent plateau, k=5 was selected because it produces five segments with meaningfully distinct product implications that k=4 collapses and k=6 fragments without adding interpretive value.

This is standard practice in product analytics: selecting k for business interpretability within a statistically equivalent range is a deliberate methodological choice, not a compromise. The full k-selection evidence — elbow curves, silhouette plots, Davies-Bouldin and Calinski-Harabasz scores across k=2 through k=8 — is documented in the accompanying notebook.

**03  —  CENTRAL FINDING**

# **Consistency predicts monetisation readiness more reliably than activity.**

The most consequential finding from the correlation analysis is counterintuitive: publishing consistency (r \= 0.793) is a stronger predictor of monetisation readiness than creator activity (r \= 0.724). Both are highly correlated with the outcome, but the direction of the gap matters for product design.

A creator who publishes on a reliable fortnightly schedule outscores one who released ten episodes in a burst last month. Spotify's current eligibility model rewards volume and recency. The data indicates that rhythm is the stronger signal. This distinction has direct implications for how the platform communicates progress to creators and how consistency scoring is calibrated across genres with structurally different publishing cadences.

A second structural observation reinforces the segmentation rationale: shows above the mean activity threshold score 80.5 points on average; shows below it score 58.3. That 22-point gap across a single threshold explains why the data's geometric optimum was k=2. The five archetypes are not an artefact — they are the product-relevant structure that lives within and around that binary divide.

**04  —  CREATOR ARCHETYPES**

# **Five segments. Five distinct problems. Five different responses required.**

| Archetype | n | Score | Dominant Tier | Urgency | Core Challenge |
| :---- | :---: | :---: | :---: | :---: | :---- |
| **Established Partners** | 85 | 86.7 | Partner-Ready (67%) | Retention | At risk of leaving, not stopping |
| **Plateau Creators** | 149 | 79.4 | Near-Eligible (68%) | High | Experienced creators quietly decelerating |
| **Rising Stars** | 147 | 65.0 | Approaching (61%) | Medium | Active and building — lack of reach, not effort |
| **Creative Strugglers** | 132 | 61.1 | Approaching (48%) | Medium | Genre cadence penalised by platform-wide scoring |
| **Dormant Potentials** | 63 | 24.9 | Pre-Monetization (56%) | Critical | Intervention window closes at 30 days inactivity |

## **Established Partners  (n \= 85, 14.8% of dataset)**

Average monetisation score: 86.7. Creator activity: 0.912 — the highest of any archetype. 67% are already Partner-Ready. News and sports shows account for 53% of this segment. These creators are not at risk of disengagement. They are at risk of platform migration. Daily news and sports podcasts have well-monetised, established alternatives on Apple Podcasts, YouTube, and Substack. The relevant product question here is not how to move these creators up the funnel — they are already at the top — but how to retain them exclusively. The intervention is not a product feature; it is a partnerships and commercial strategy: premium tooling, early feature access, and dedicated account relationships for the top decile.

## **Plateau Creators  (n \= 149, 25.9% of dataset)**

Average monetisation score: 79.4. Platform maturity: 0.731 — the highest in the dataset. Average episode count: 808 — also the highest. Yet creator activity has fallen to 0.432 and is declining. 68% are Near-Eligible; 22% are already Partner-Ready. These are Spotify's most experienced creators, and they are quietly decelerating. They are not churned — they are in the process of churning — and this is the most consequential distinction in the analysis.

Experienced creators who reduce publishing frequency rarely reverse that trajectory without a specific, well-timed prompt. The intervention is a personalised milestone notification: not a generic re-engagement push, but a data-specific message — "You are eight episodes from Partner eligibility" — delivered before 30 days of declining activity, not after. The timing requirement is the execution detail that determines whether this intervention works.

## **Rising Stars  (n \= 147, 25.5% of dataset)**

Average monetisation score: 65.0. Creator activity: 0.460 — actively building. Average episode count: 168 — the youngest catalogue of any archetype. 61% Approaching tier; 33% already Near-Eligible. These creators are doing what the platform asks of them: publishing consistently, investing in their content, building an audience. Their gap is not behavioural — it is structural. They lack the reach that would accelerate their trajectory toward Partner eligibility.

The intervention is algorithmic, not communicative. Surfacing shows from this archetype to new listener pools when they achieve four or more consecutive weeks of consistent publishing costs Spotify negligibly and generates strong creator loyalty: the creator associates their breakthrough moment with platform support rather than organic luck.

## **Creative Strugglers  (n \= 132, 22.9% of dataset)**

Average monetisation score: 61.1. Explicit content rate: 71.2%, compared to 41.1% across the full dataset. Comedy, arts, and true crime account for the top three categories. Average episode count: 412 — these are not new shows. Creator activity is 0.360 and consistency is 0.566. On the surface, this looks like a motivation or effort problem. It is not.

Comedy, arts, and true crime content is structurally episodic. Publishing every week is not the genre norm, and scoring these creators against a platform-wide cadence baseline that was calibrated on news and business podcasts systematically undervalues them. The correct intervention is a recalibration of consistency scoring to use genre-relative baseline cadence rather than a single platform-wide average. This is a metrics design problem, and it has a metrics design solution.

## **Dormant Potentials  (n \= 63, 10.9% of dataset)**

Average monetisation score: 24.9. Creator activity: 0.160. 56% Pre-Monetization. Average episode count: 68 — these shows barely passed the starting line. 20.6% have low-effort descriptions, the highest proportion of any archetype. 44% sit in the Building tier and remain technically reachable.

Research on creator platform reactivation consistently shows that intervention effectiveness drops sharply after 60 days of inactivity; on comparable platforms, reactivation rates fall below 8% at that threshold. The 30-day mark is the operational boundary. The message must be specific — not "We miss you" but "Your last episode received X listens; here is what your audience looked like when you were publishing actively" — and the trigger must be automated, not manual. Once this cohort crosses 60 days of silence, the investment in reactivation is unlikely to be recovered.

**05  —  PRODUCT RECOMMENDATIONS**

# **Five interventions, ordered by urgency and addressable population.**

The following recommendations are sequenced to reflect both intervention urgency and the size of the addressable population. Each is scoped to a specific archetype, a specific mechanism, and a specific success metric.

| \# | Intervention | Mechanism | Success Metric |
| ----- | :---- | :---- | :---- |
| **1** | **Near-Eligible awareness (212 shows)** | In-app notification: "You are closer than you think." Personalised progress message tied to specific eligibility gap. | % of Near-Eligible creators moving to Partner-Ready within 90 days |
| **2** | **Plateau Creator re-engagement (149 shows)** | Personalised milestone alert fired at 20 days of declining activity, citing specific episode gap to Partner threshold. | Publishing restart rate within 14 days of notification |
| **3** | **Rising Stars discovery boost (147 shows)** | Algorithmic amplification for shows with 4+ consecutive consistent weeks, surfaced to matched listener pools. | Monthly listener growth rate vs. control cohort |
| **4** | **Genre-relative consistency scoring (132 shows)** | Recalibrate consistency scores against category baseline cadence rather than platform-wide average. | Consistency score delta for comedy/arts/true crime vs. pre-change baseline |
| **5** | **Dormant reactivation trigger (63 shows)** | Automated data-specific message at 30 days: audience size, listening patterns, and last-episode performance. | Reactivation rate within 30 days of trigger; flag cohort for deprecation at 60 days |

**06  —  LIMITATIONS & HONEST ASSESSMENT**

# **What this analysis can and cannot claim.**

The behavioural signals used in this project are engineered proxies. The Spotify API does not expose the variables that a platform-side data scientist would use directly — completion rate, follower growth, ad revenue, listener retention curves. What is available publicly is structural: episode count, publishing metadata, content categorisation, and description quality. The features built from these variables are defensible approximations, not direct measurements. The clustering structure would sharpen materially with access to real listener engagement data.

The dataset covers 576 English-language shows across 10 categories. Non-English creators, regional markets, and long-tail content categories are not represented. The Spotify API rate limit interrupted collection at show 600 of a planned 800, introducing a uniform gap of 19 to 25 shows per category — small and evenly distributed, but not zero.

The overall silhouette score at k=5 is 0.221. The clusters are real but not sharply delineated, which is expected in behavioural data where creator trajectories overlap. Established Partners and Plateau Creators, for example, share high platform maturity scores and differ primarily on the activity dimension. These archetypes should be read as dominant tendencies within a continuous space, not as discrete mutually exclusive categories.

Finally, the recommendations in Section 5 are directional. Sizing the engineering investment required for each intervention, estimating the conversion rates needed to justify that investment, and stress-testing these findings against a broader or international creator population are all necessary steps before any of these recommendations enter a product roadmap.

*Full methodology, source code, and notebooks available on request.*

*Data collected via the Spotify Web API. Project completed independently as a portfolio case study.*