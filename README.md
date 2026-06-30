# Maritime Port Network Performance Prediction

A graph-based ML model that predicts port operational performance (CPPI rank) from network structure, geography, infrastructure, and economic scale. Built on 369 ports, combining World Port Index, CPPI, and WSC container data.

## Summary

Does a port's position in the global shipping network predict how well it actually performs? This project builds a graph of 3,635 world ports, engineers structural features (graph centrality, Node2Vec embeddings), geographic features, infrastructure data, and economic features, then tests how well they predict the World Bank's Container Port Performance Index (CPPI), a real-world operational efficiency ranking.

**Headline result:** structural network position alone explains a moderate amount of CPPI rank variance (Spearman around 0.43-0.47). Adding economic scale (container volume / TEU) nearly doubles that, reaching **0.672** with an Optuna-tuned LightGBM model on 5-fold CV. TEU data coverage is sparse though (95 of 369 ports), and that sparsity itself becomes part of the analysis.

## Data sources

- **World Port Index (WPI)**: 3,805 ports with lat/lon and infrastructure attributes
- **CPPI 2023** (World Bank): 405 ports with container port performance rank, the target variable
- **World Shipping Council Top 50**: annual TEU by port, 2004-2023

These three sources use inconsistent naming conventions: transliterations, port-complex naming, historical names. A fuzzy entity-matching pipeline (RapidFuzz, substring boosting, manual override review) links them at a 92%+ match rate, documented in `src/entity_matching.py` and `src/container_ports_matching.py`.

## Methodology

**1. Graph construction** (`src/graph_and_features.py`)
Ports are connected via KNN (k=8, haversine distance) plus same-water-body edges. The distance threshold was empirically swept from 300km to 2500km, and 1,500km was chosen as the point where connectivity plateaus (95.6% of nodes land in the largest component, versus 95.5% at 1,500km, so going further gave diminishing returns).

**2. Feature engineering** (`src/feature_engineering.py`)
Four feature families, built to be directly comparable:
- **Handcrafted graph features**: degree, betweenness, closeness, clustering, eigenvector centrality (both unweighted and distance-weighted)
- **Node2Vec embeddings**: 16-dim learned graph representations
- **Geographic**: lat/lon, distance to nearest mega-hub, regional port density at two radii
- **Infrastructure**: channel/pier depth, harbor size/type, crane presence (from WPI)
- **Economic**: TEU (real and WSC rank), tested both with sparse real data and with structure-based imputation for missing ports

**3. Modeling** (`src/train_and_evaluate.py`)
LightGBM regression on CPPI rank, 5-fold CV, with Spearman as the primary metric since CPPI is ordinal. Five model variants isolate which feature family actually drives performance:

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

**Economic scale matters more than network position.** TEU/WSC rank features nearly double the Spearman correlation over structural features alone (0.47 to 0.67). A port's network position explains some of its performance, but raw economic scale and trade volume explain substantially more.

**Node2Vec slightly outperforms handcrafted centrality** (A2=0.471 vs A1=0.426), but combining them (A3=0.443) doesn't help and sometimes hurts. This suggests Node2Vec already captures most of the useful structural signal, and the handcrafted features mostly add noise rather than complementary information. A2 and A3 also show meaningful run-to-run variance (std up to 0.13) because of Node2Vec's stochastic random walks, while A1 stays more stable across runs.

**TEU imputation doesn't help, and that's a useful negative result.** Imputing TEU for the 274 ports lacking real data, using an auxiliary model trained only on graph/geo/infra features, doesn't actually improve performance (B2=0.638 vs B=0.642, well within noise). The imputed values end up being a re-encoding of structural features the model already has access to, not genuinely new economic information. Worth disclosing rather than hiding.

**Case study: Savannah, GA.** This is a top-30 global container port by volume (4.6M TEU, WSC rank 28), yet CPPI ranks it 395th out of 405, making it one of the worst-performing ports in the world by operational efficiency despite strong structural and economic indicators. SHAP analysis confirms the model correctly flags this as a major anomaly: high-volume, well-connected, yet severely underperforming, consistent with the US port congestion issues documented during the CPPI measurement window. This finding holds up across every model variant tested.

**Regional residual patterns.** East Asia and South Asia ports systematically underperform their structural/economic prediction (mean residual around +18), while Africa/Indian Ocean ports systematically overperform (around -19). This points to country-level operational or governance factors that aren't captured by network position or economic scale alone.

## Limitations (disclosed, not hidden)

- **Spatial leakage**: standard K-Fold CV is used, so nearby ports can share graph features and end up split across train/test folds, inflating reported performance somewhat. Spatial CV (region-based GroupKFold, for instance) is noted as future work.
- **TEU coverage**: only 95 of 369 CPPI-matched ports have real TEU data (38 from the WSC top-50, 60 hand-patched from public sources for top CPPI-ranked ports missing from the WSC list). This is the main ceiling on Model B's performance.
- **Node2Vec stochasticity**: embeddings vary run-to-run due to random walk sampling, which shows up as meaningful variance in the A2/A3 results.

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
