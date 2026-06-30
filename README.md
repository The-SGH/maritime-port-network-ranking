# Maritime Port Network Performance Prediction

Graph-based ML model predicting port operational performance (CPPI rank) from network structure, geography, infrastructure, and economic scale — 369 ports, World Port Index + CPPI + WSC container data.

## Summary

Does a port's position in the global shipping network predict how well it actually performs? This project builds a graph of 3,635 world ports, engineers structural (graph centrality, Node2Vec embeddings), geographic, infrastructure, and economic features, and tests how well they predict the World Bank's Container Port Performance Index (CPPI) — a real-world operational efficiency ranking.

**Headline result:** structural network position alone explains a moderate amount of CPPI rank variance (Spearman ≈ 0.43–0.47); adding economic scale (container volume / TEU) nearly doubles that to **0.672** (Optuna-tuned LightGBM, 5-fold CV) — but TEU data coverage is sparse (95/369 ports), which itself becomes part of the analysis.

## Data sources

- **World Port Index (WPI)** — 3,805 ports, lat/lon, infrastructure attributes
- **CPPI 2023** (World Bank) — 405 ports, container port performance rank (target variable)
- **World Shipping Council Top 50** — annual TEU by port, 2004–2023

These three sources use inconsistent naming conventions (transliterations, port-complex naming, historical names). A fuzzy entity-matching pipeline (RapidFuzz, substring boosting, manual override review) links them at 92%+ match rate, documented in `src/entity_matching.py` and `src/container_ports_matching.py`.

## Methodology

**1. Graph construction** (`src/graph_and_features.py`)
Ports connected via KNN (k=8, haversine distance) + same-water-body edges. Distance threshold empirically swept (300km–2500km); 1,500km chosen as the point where connectivity plateaus (95.6% of nodes in the largest component, vs. 95.5% at 1,500km — diminishing returns beyond this).

**2. Feature engineering** (`src/feature_engineering.py`)
Four feature families, built to be directly comparable:
- **Handcrafted graph features** — degree, betweenness, closeness, clustering, eigenvector centrality (both unweighted and distance-weighted)
- **Node2Vec embeddings** — 16-dim learned graph representations
- **Geographic** — lat/lon, distance to nearest mega-hub, regional port density (two radii)
- **Infrastructure** — channel/pier depth, harbor size/type, crane presence (WPI)
- **Economic** — TEU (real + WSC rank), tested both with sparse real data and with structure-based imputation for missing ports

**3. Modeling** (`src/train_and_evaluate.py`)
LightGBM regression on CPPI rank, 5-fold CV, Spearman as primary metric (CPPI is ordinal). Five model variants isolate which feature family drives performance:

| Model | Features | Spearman (mean ± std) |
|---|---|---|
| Baseline | WSC rank only (no ML) | 0.341 |
| A1 | Handcrafted graph + geo + infra | 0.426 ± 0.073 |
| A2 | Node2Vec + geo + infra | 0.471 ± 0.126 |
| A3 | A1 + A2 combined | 0.443 ± 0.121 |
| B | A3 + real TEU/WSC economic features | 0.642 ± 0.103 |
| B2 | A3 + structure-imputed TEU | 0.638 ± 0.112 |
| **B-tuned** | **B, Optuna-tuned (50 trials)** | **0.672 ± 0.095** |

**4. Explainability** (`src/explain.py`)
SHAP analysis with stability testing across CV folds, case studies, and regional residual analysis.

## Key findings

**Economic scale matters more than network position.** TEU/WSC rank features nearly double Spearman correlation over structural features alone (0.47 → 0.67) — a port's network position explains *some* of its performance, but raw economic scale and trade-volume signals explain substantially more.

**Node2Vec slightly outperforms handcrafted centrality** (A2=0.471 vs A1=0.426), but combining them (A3=0.443) doesn't help and sometimes hurts — suggesting Node2Vec already captures most of the useful structural signal, and handcrafted features add noise rather than complementary information. A2/A3 also show meaningful run-to-run variance (std up to 0.13) due to Node2Vec's stochastic random walks; A1 is more stable.

**TEU imputation doesn't help (an honest negative result).** Imputing TEU for the 274 ports lacking real data, using an auxiliary model trained only on graph/geo/infra features, does not improve performance (B2=0.638 vs B=0.642 — within noise). The imputed values are a re-encoding of structural features the model already has access to, not genuinely new economic information. Disclosed rather than hidden.

**Case study — Savannah, GA.** A top-30 global container port by volume (4.6M TEU, WSC rank 28) that CPPI ranks 395th out of 405 — one of the worst-performing ports in the world by operational efficiency, despite strong structural and economic indicators. SHAP analysis confirms the model correctly identifies this as a major anomaly: high-volume, well-connected, yet severely underperforming, consistent with known US port congestion issues during the CPPI measurement window. This finding is stable across every model variant tested.

**Regional residual patterns.** East Asia and South Asia ports systematically underperform their structural/economic prediction (mean residual +18); Africa/Indian Ocean ports systematically overperform (-19) — suggesting country-level operational or governance factors not captured by network position or economic scale.

## Limitations (disclosed, not hidden)

- **Spatial leakage**: standard K-Fold CV is used; nearby ports share graph features and may appear across train/test folds, inflating reported performance. Spatial CV (e.g. region-based GroupKFold) is noted as future work.
- **TEU coverage**: only 95/369 CPPI-matched ports have real TEU data (38 from WSC top-50, 60 hand-patched from public sources for top CPPI-ranked ports missing from the WSC list). This is the primary ceiling on Model B's performance.
- **Node2Vec stochasticity**: embeddings vary run-to-run due to random walk sampling, producing meaningful variance in A2/A3 results.

## Repo structure

```
src/
  entity_matching.py            CPPI <-> WPI fuzzy matching
  container_ports_matching.py   WSC container ports <-> WPI fuzzy matching
  graph_and_features.py         Port graph construction
  feature_engineering.py        Graph, Node2Vec, geographic, infra, TEU features
  infra.py                      WPI infrastructure feature extraction
  train_and_evaluate.py         Model training, CV, comparison table
  explain.py                    SHAP analysis, case studies, regional residuals
data/
  raw/                          Source CSVs (WPI, CPPI, WSC, manual TEU patch)
  processed/                    Matched entities, feature table, predictions
outputs/
  plots/                        SHAP plots, waterfall case studies, regional heatmap
```

## Running it

```bash
pip install -r requirements.txt

python src/entity_matching.py
python src/container_ports_matching.py
python src/feature_engineering.py
python src/train_and_evaluate.py
python src/explain.py
```

## Stack

Python, pandas, NetworkX, Node2Vec, RapidFuzz, LightGBM, Optuna, SHAP, scikit-learn
