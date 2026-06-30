"""
feature_engineering.py

Step 4: feature extraction on top of the WPI port graph built in
graph_and_features.py. Still target-blind -- no CPPI join happens here.

Imports the graph-building pipeline from graph_and_features.py rather than
duplicating it, so node/edge/graph construction has a single source of truth.

Contains TWO versions of centrality computation, kept side by side
intentionally (not one replacing the other):
  - compute_graph_features()           : original, unweighted (hop-count) version
  - compute_graph_features_weighted()  : betweenness/closeness weighted by
                                          distance_km, added after the
                                          unweighted version surfaced a known
                                          pathology -- see docstring below.

TEU PATCHING (added June 2026):
  Original container_wpi_matches.csv only covered 38/374 CPPI ports (WSC top-50
  source). teu_manual_patch.csv adds hand-researched 2019 TEU for 60 additional
  CPPI ports. Combined coverage: ~98 ports with TEU, ~276 still null.
  Null TEU -> LightGBM handles natively; wsc_rank=51 for non-WSC ports gives
  a clean ordinal signal across all 369 ports.
"""

import os
import pandas as pd
import networkx as nx
import numpy as np
from node2vec import Node2Vec

from graph_and_features import (
    load_wpi_nodes,
    build_candidate_edges,
    build_graph,
    largest_connected_component,
    FINAL_DISTANCE_THRESHOLD_KM,
)

from infra import load_infrastructure_features_final

# ── paths ─────────────────────────────────────────────────────────────────────
RAW_DIR = r"C:\Data\CV Projects\shipping\data\raw"
PROCESSED_DIR = r"C:\Data\CV Projects\shipping\data\processed"

WSC_CSV = os.path.join(RAW_DIR, "List_of_busiest_container_ports.csv")
MANUAL_PATCH_CSV = os.path.join(RAW_DIR, "teu_manual_patch.csv")
CONTAINER_MATCHES_CSV = os.path.join(PROCESSED_DIR, "container_wpi_matches.csv")
CPPI_MATCHES_CSV = os.path.join(PROCESSED_DIR, "cppi_wpi_matches.csv")
WPI_CSV = os.path.join(RAW_DIR, "UpdatedPub150.csv")


def compute_graph_features(G: nx.Graph) -> pd.DataFrame:
    """
    Compute standard graph-theoretic features for every node in G.
    Intended to be called on the LARGEST CONNECTED COMPONENT, not the full
    disconnected graph -- closeness/betweenness centrality are only well-
    defined within a connected component.

    Returns a DataFrame indexed by wpi_idx with columns:
      - degree
      - betweenness_centrality
      - closeness_centrality
      - clustering_coefficient
      - eigenvector_centrality

    KNOWN ISSUE (kept for record, fixed in _weighted version):
    Unweighted betweenness treats every edge as equal cost -- remote nodes
    with a single long bridging edge score artificially high.
    """
    print("Computing degree...")
    degree = dict(G.degree())

    print("Computing betweenness centrality (slowest step)...")
    betweenness = nx.betweenness_centrality(G)

    print("Computing closeness centrality...")
    closeness = nx.closeness_centrality(G)

    print("Computing clustering coefficient...")
    clustering = nx.clustering(G)

    print("Computing eigenvector centrality...")
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        print("WARNING: eigenvector centrality failed to converge; filling NaN.")
        eigenvector = {n: float("nan") for n in G.nodes()}

    features = pd.DataFrame({
        "degree": degree,
        "betweenness_centrality": betweenness,
        "closeness_centrality": closeness,
        "clustering_coefficient": clustering,
        "eigenvector_centrality": eigenvector,
    })
    features.index.name = "wpi_idx"
    return features


def compute_graph_features_weighted(G: nx.Graph) -> pd.DataFrame:
    """
    Betweenness and closeness weighted by distance_km.
    Fixes hop-count blindness pathology in unweighted version --
    long bridging edges now cost what they actually cost.
    Degree, clustering, eigenvector left unweighted (no same pathology).
    """
    print("Computing degree...")
    degree = dict(G.degree())

    print("Computing DISTANCE-WEIGHTED betweenness centrality (slowest step)...")
    betweenness = nx.betweenness_centrality(G, weight="distance_km")

    print("Computing DISTANCE-WEIGHTED closeness centrality...")
    closeness = nx.closeness_centrality(G, distance="distance_km")

    print("Computing clustering coefficient (unweighted)...")
    clustering = nx.clustering(G)

    print("Computing eigenvector centrality (unweighted)...")
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        print("WARNING: eigenvector centrality failed to converge; filling NaN.")
        eigenvector = {n: float("nan") for n in G.nodes()}

    features = pd.DataFrame({
        "degree": degree,
        "betweenness_centrality_weighted": betweenness,
        "closeness_centrality_weighted": closeness,
        "clustering_coefficient": clustering,
        "eigenvector_centrality": eigenvector,
    })
    features.index.name = "wpi_idx"
    return features


def compute_node2vec_embeddings(G: nx.Graph, dimensions: int = 16,
                                walk_length: int = 30, num_walks: int = 200,
                                workers: int = 1) -> pd.DataFrame:
    """
    16-dim Node2Vec embeddings. Target-blind.
    workers=1 avoids Windows multiprocessing issues.
    """
    node2vec = Node2Vec(G, dimensions=dimensions, walk_length=walk_length,
                        num_walks=num_walks, workers=workers, quiet=True)
    model = node2vec.fit(window=10, min_count=1, batch_words=4)

    embeddings = {int(node): model.wv[node] for node in model.wv.index_to_key}
    emb_df = pd.DataFrame.from_dict(embeddings, orient="index",
                                    columns=[f"n2v_{i}" for i in range(dimensions)])
    emb_df.index.name = "wpi_idx"
    return emb_df


def compute_geographic_features(nodes: pd.DataFrame) -> pd.DataFrame:
    """
    Geographic features:
      - lat, lon
      - abs_lat: proxy for distance from equatorial trade lanes
      - dist_to_nearest_megahub_km: haversine to closest is_mega_hub port
      - regional_port_density_500km: WPI ports within 500km
      - regional_port_density_200km: WPI ports within 200km (tighter signal)

    Megahub coords sourced from container_wpi_matches.csv (top-10 TEU ports).
    """
    from sklearn.metrics.pairwise import haversine_distances

    container_df = pd.read_csv(CONTAINER_MATCHES_CSV)
    megahubs = container_df[
        container_df["is_mega_hub"] & container_df["wpi_idx"].notna()
    ].copy()
    megahub_coords = megahubs[["wpi_lat", "wpi_lon"]].dropna().values

    coords = nodes[["lat", "lon"]].values
    coords_rad = np.radians(coords)
    megahub_coords_rad = np.radians(megahub_coords)

    dist_matrix = haversine_distances(coords_rad, megahub_coords_rad) * 6371
    dist_to_nearest = dist_matrix.min(axis=1)

    full_dist = haversine_distances(coords_rad, coords_rad) * 6371
    density_500 = (full_dist < 500).sum(axis=1) - 1
    density_200 = (full_dist < 200).sum(axis=1) - 1

    geo_df = pd.DataFrame({
        "lat": nodes["lat"].values,
        "lon": nodes["lon"].values,
        "abs_lat": np.abs(nodes["lat"].values),
        "dist_to_nearest_megahub_km": dist_to_nearest,
        "regional_port_density_500km": density_500,
        "regional_port_density_200km": density_200,
    }, index=nodes.index)
    geo_df.index.name = "wpi_idx"
    return geo_df


def compute_teu_features() -> pd.DataFrame:
    """
    Build TEU feature table with maximum coverage by merging three sources
    in priority order (higher priority wins on conflict):

      1. container_wpi_matches.csv  -- WSC top-50, already matched to wpi_idx
                                       (38 CPPI ports covered)
      2. teu_manual_patch.csv       -- hand-researched 2019 TEU for top CPPI
                                       ports missing from WSC list
                                       (60 additional ports)
      3. cppi_wpi_matches.csv       -- used only for name->wpi_idx lookup
                                       for manual patch entries

    Output columns (indexed by wpi_idx):
      - TEU_2019        : raw TEU in thousands (NaN if unavailable)
      - log1p_TEU       : log1p(TEU_2019 * 1000), NaN-safe
      - wsc_rank        : WSC rank 1-50 if in WSC list, else 51
      - is_mega_hub     : top-10 by TEU across all sources combined
      - is_wsc_top50    : binary flag, 1 if in WSC list

    Design notes:
      - TEU_2019_thousands in manual patch -> multiply by 1000 for raw TEU
      - log1p applied to raw TEU (not thousands) for consistency with
        original container_wpi_matches.csv log1p_TEU
      - wsc_rank=51 is a deliberate signal: "not a major container hub"
        LightGBM can split on this cleanly; it's not a missing value
      - NaN TEU still gets wsc_rank=51 and is_mega_hub=False
    """
    # --- Source 1: WSC matches (already has wpi_idx) ---
    wsc_matches = pd.read_csv(CONTAINER_MATCHES_CSV)
    wsc_matches = wsc_matches.dropna(subset=["wpi_idx"]).copy()
    wsc_matches["wpi_idx"] = wsc_matches["wpi_idx"].astype(int)

    # Load WSC ranks
    wsc_df = pd.read_csv(WSC_CSV)
    wsc_df = wsc_df[["Port", "Rank", "2019"]].copy()
    wsc_df["2019"] = wsc_df["2019"].astype(str).str.replace(",", "").str.strip()
    wsc_df["TEU_2019"] = pd.to_numeric(wsc_df["2019"], errors="coerce") * 1000

    wsc_matches = wsc_matches.merge(
        wsc_df[["Port", "Rank", "TEU_2019"]],
        left_on="query_name", right_on="Port", how="left"
    )
    wsc_matches = wsc_matches.rename(columns={"Rank": "wsc_rank"})
    wsc_matches["is_wsc_top50"] = wsc_matches["wsc_rank"].notna().astype(int)

    source1 = wsc_matches[["wpi_idx", "TEU_2019", "wsc_rank", "is_wsc_top50"]].copy()

    # --- Source 2: manual patch (name->wpi_idx via cppi_wpi_matches) ---
    patch = pd.read_csv(MANUAL_PATCH_CSV)
    patch["TEU_2019"] = patch["TEU_2019_thousands"] * 1000

    cppi = pd.read_csv(CPPI_MATCHES_CSV)
    cppi = cppi[cppi["match_status"].isin(["auto", "override"])].dropna(subset=["wpi_idx"])
    cppi["wpi_idx"] = cppi["wpi_idx"].astype(int)

    # Normalise names for join -- uppercase strip
    cppi["cppi_name_norm"] = cppi["cppi_name"].str.upper().str.strip()
    patch["cppi_name_norm"] = patch["cppi_name"].str.upper().str.strip()

    patch = patch.merge(
        cppi[["cppi_name_norm", "wpi_idx"]],
        on="cppi_name_norm", how="left"
    )

    unmatched_patch = patch[patch["wpi_idx"].isna()]
    if len(unmatched_patch) > 0:
        print(f"WARNING: {len(unmatched_patch)} manual patch entries could not be "
              f"matched to wpi_idx:")
        print(unmatched_patch["cppi_name"].tolist())

    patch = patch.dropna(subset=["wpi_idx"]).copy()
    patch["wpi_idx"] = patch["wpi_idx"].astype(int)
    patch["wsc_rank"] = 51       # not in WSC list by definition
    patch["is_wsc_top50"] = 0

    source2 = patch[["wpi_idx", "TEU_2019", "wsc_rank", "is_wsc_top50"]].copy()

    # --- Merge: source1 takes priority over source2 on conflict ---
    combined = pd.concat([source1, source2], ignore_index=True)
    # Drop duplicates keeping source1 (which came first)
    combined = combined.drop_duplicates(subset=["wpi_idx"], keep="first")
    combined = combined.set_index("wpi_idx")

    # Fill wsc_rank for anything still missing
    combined["wsc_rank"] = combined["wsc_rank"].fillna(51).astype(int)
    combined["is_wsc_top50"] = combined["is_wsc_top50"].fillna(0).astype(int)

    # log1p_TEU (NaN-safe)
    combined["log1p_TEU"] = np.log1p(combined["TEU_2019"].fillna(0))
    combined.loc[combined["TEU_2019"].isna(), "log1p_TEU"] = np.nan

    # is_mega_hub: top 10 by TEU across all sources
    top10_teu = combined["TEU_2019"].dropna().nlargest(10)
    combined["is_mega_hub"] = combined["TEU_2019"].isin(top10_teu.values).astype(int)

    print(f"TEU features built: {len(combined)} ports")
    print(f"  TEU non-null: {combined['TEU_2019'].notna().sum()}")
    print(f"  WSC top-50:   {combined['is_wsc_top50'].sum()}")
    print(f"  Mega-hubs:    {combined['is_mega_hub'].sum()}")

    return combined

def compute_teu_imputation(feature_table: pd.DataFrame) -> pd.DataFrame:
    """
    Impute log1p_TEU for ports missing real TEU data, using an auxiliary
    LightGBM regressor trained ONLY on graph + geo + infra features (no CPPI,
    no target leakage) for the 95 ports that DO have real TEU.

    Adds two new columns:
      - log1p_TEU_imputed : real TEU where available, model-predicted
                             elsewhere (always non-null)
      - teu_is_imputed    : 1 if this row's value is imputed, 0 if real
                             (lets downstream models / SHAP distinguish them)

    IMPORTANT CAVEAT (disclose in README):
    Because the imputation model is trained on graph/geo/infra features and
    Model B2 then uses the imputed TEU as a feature alongside those same
    graph/geo/infra features, there is a soft circularity: imputed TEU is
    partially a re-encoding of structural features the model already has
    access to. This is NOT full target leakage (CPPI rank never enters the
    imputation step), but the "economic signal" for the 274 imputed ports
    is weaker / more correlated with existing features than the real TEU
    signal for the 95 labeled ports. Treat A4/B2 results accordingly --
    framed as "structural proxy for economic scale," not real economic data.
    """
    import lightgbm as lgb

    impute_features = (
        ["degree", "betweenness_centrality", "closeness_centrality",
         "clustering_coefficient", "eigenvector_centrality",
         "betweenness_centrality_weighted", "closeness_centrality_weighted"]
        + [f"n2v_{i}" for i in range(16)]
        + ["lat", "lon", "abs_lat", "dist_to_nearest_megahub_km",
           "regional_port_density_500km", "regional_port_density_200km"]
        + ["Channel Depth (m)", "Cargo Pier Depth (m)"]
    )
    impute_features = [c for c in impute_features if c in feature_table.columns]

    df = feature_table.copy()
    labeled = df[df["log1p_TEU"].notna()]
    unlabeled = df[df["log1p_TEU"].isna()]

    print(f"TEU imputation: training on {len(labeled)} labeled ports, "
          f"imputing {len(unlabeled)} ports")

    X_train = labeled[impute_features].values
    y_train = labeled["log1p_TEU"].values

    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=8,           # very conservative -- only ~95 training rows
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    df["log1p_TEU_imputed"] = df["log1p_TEU"]
    df["teu_is_imputed"] = 0
    if len(unlabeled) > 0:
        X_unlabeled = unlabeled[impute_features].values
        preds = model.predict(X_unlabeled)
        preds = np.clip(preds, 0, y_train.max())  # don't extrapolate beyond observed range
        df.loc[unlabeled.index, "log1p_TEU_imputed"] = preds
        df.loc[unlabeled.index, "teu_is_imputed"] = 1

    print(f"  Imputed log1p_TEU range: {df.loc[unlabeled.index, 'log1p_TEU_imputed'].min():.2f} "
          f"to {df.loc[unlabeled.index, 'log1p_TEU_imputed'].max():.2f}")
    print(f"  Real log1p_TEU range:    {y_train.min():.2f} to {y_train.max():.2f}")

    return df


def build_feature_table(nodes: pd.DataFrame, G_largest: nx.Graph,
                        graph_features: pd.DataFrame,
                        graph_features_weighted: pd.DataFrame) -> pd.DataFrame:
    """
    Join all target-blind features into one table on wpi_idx.
    Only nodes in G_largest (LCC) are kept.
    CPPI join happens downstream in train_and_evaluate.py.

    Columns in output:
      Graph (unweighted): degree, betweenness_centrality, closeness_centrality,
                          clustering_coefficient, eigenvector_centrality
      Graph (weighted):   betweenness_centrality_weighted,
                          closeness_centrality_weighted
      Node2Vec:           n2v_0 ... n2v_15
      Geographic:         lat, lon, abs_lat, dist_to_nearest_megahub_km,
                          regional_port_density_500km, regional_port_density_200km
      Infrastructure:     Channel Depth (m), Cargo Pier Depth (m), Harbor Size,
                          Harbor Type, Cranes - Fixed, Cranes - Mobile
      TEU:                TEU_2019, log1p_TEU, wsc_rank, is_mega_hub, is_wsc_top50
    """
    lcc_nodes = set(G_largest.nodes())
    base = nodes[nodes.index.isin(lcc_nodes)].copy()

    print("Computing Node2Vec embeddings...")
    emb = compute_node2vec_embeddings(G_largest)

    print("Computing geographic features...")
    geo = compute_geographic_features(nodes)

    print("Loading infrastructure features...")
    infra = load_infrastructure_features_final()

    print("Building TEU features...")
    teu = compute_teu_features()

    feature_table = (base
        .join(graph_features, how="left")
        .join(graph_features_weighted[[
            "betweenness_centrality_weighted",
            "closeness_centrality_weighted"
        ]], how="left")
        .join(emb, how="left")
        .join(geo[[
            "abs_lat",
            "dist_to_nearest_megahub_km",
            "regional_port_density_500km",
            "regional_port_density_200km",
        ]], how="left")
        .join(infra, how="left")
        .join(teu, how="left")
    )

    # wsc_rank: ports not in TEU table at all get 51
    feature_table["wsc_rank"] = feature_table["wsc_rank"].fillna(51).astype(int)
    feature_table["is_wsc_top50"] = feature_table["is_wsc_top50"].fillna(0).astype(int)
    feature_table["is_mega_hub"] = feature_table["is_mega_hub"].fillna(0).astype(int)

    print(f"\nFeature table: {len(feature_table)} rows x {len(feature_table.columns)} cols")
    print(f"TEU non-null: {feature_table['log1p_TEU'].notna().sum()} ports")
    print(f"WSC top-50:   {feature_table['is_wsc_top50'].sum()} ports")
    return feature_table


# ── k_sweep (kept, not called from __main__) ──────────────────────────────────
def k_sweep(nodes: pd.DataFrame, k_values: list = None,
            distance_threshold_km: float = FINAL_DISTANCE_THRESHOLD_KM):
    """
    Re-run edge construction across several k values.
    Run interactively once -- output captured in comment block in
    compute_graph_features(). Not re-run from __main__.
    """
    print()
    print("=" * 70)
    print(f"K SWEEP (distance threshold fixed at {distance_threshold_km}km)")
    print("=" * 70)
    for k in (k_values or [8, 10, 12, 15, 20]):
        edges_k = build_candidate_edges(
            nodes, k=k, distance_threshold_km=distance_threshold_km
        )
        G_k = build_graph(nodes, edges_k)
        G_largest_k, _ = largest_connected_component(G_k)
        betweenness_k = nx.betweenness_centrality(G_largest_k)
        top_node = max(betweenness_k, key=betweenness_k.get)
        top_name = nodes.loc[top_node, "name"]
        top_score = betweenness_k[top_node]
        print(f"k={k:>3}  |  nodes={G_largest_k.number_of_nodes():>4}  |  "
              f"edges={G_largest_k.number_of_edges():>5}  |  "
              f"max betweenness={top_score:.3f} ({top_name})")
    print("=" * 70)


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    nodes = load_wpi_nodes()
    edges = build_candidate_edges(
        nodes, distance_threshold_km=FINAL_DISTANCE_THRESHOLD_KM
    )
    G = build_graph(nodes, edges)
    G_largest, components = largest_connected_component(G)

    print(f"Graph: {G_largest.number_of_nodes()} nodes, "
          f"{G_largest.number_of_edges()} edges (LCC)")

    print("\n" + "=" * 60)
    print("UNWEIGHTED CENTRALITY")
    print("=" * 60)
    graph_features = compute_graph_features(G_largest)

    print("\n" + "=" * 60)
    print("WEIGHTED CENTRALITY")
    print("=" * 60)
    graph_features_weighted = compute_graph_features_weighted(G_largest)

    print("\n" + "=" * 60)
    print("BUILDING FEATURE TABLE")
    print("=" * 60)
    feature_table = build_feature_table(
        nodes, G_largest, graph_features, graph_features_weighted
    )

    print("\n" + "=" * 60)
    print("TEU IMPUTATION (for Model B2)")
    print("=" * 60)
    feature_table = compute_teu_imputation(feature_table)

    feature_table.to_csv(
        os.path.join(PROCESSED_DIR, "port_features.csv"), index=True
    )
    print(f"Saved: {os.path.join(PROCESSED_DIR, 'port_features.csv')}")
    print(feature_table.describe().to_string())