"""
graph_and_features.py

Step 3: graph construction from WPI (target-blind -- built independent of
CPPI ranking/matching results; that join happens elsewhere, downstream).

Build order:
  1. Load WPI, build node table (port id, name, lat, lon, primary water body)
  2. KNN by haversine (k=5-10) -- candidate edges
  3. Edge rule: shared primary World Water Body OR haversine distance <= 300km
  4. Restrict to largest connected component

Notes from EDA (confirmed via direct inspection of UpdatedPub150.csv):
  - Latitude/Longitude: 0 missing, 0 invalid (0,0) across all 3805 rows.
  - World Water Body: 0 missing; semicolon-delimited, ordered specific -> general
    (e.g. "Caribbean Sea; North Atlantic Ocean"). 125/131 multi-part values end
    in a recognized ocean name; the 6 exceptions are Great Lakes entries
    ("Lake Ontario; Great Lakes") following the same specific->general pattern.
    Component counts: 999 single, 2316 two-part, 490 three-part -- "first
    component" is well-defined for all rows.
  - IHO S-130 Sea Area: confirmed DEAD FIELD. 1 unique value across all 3805
    rows (blank-string padding). Not used. World Water Body (primary component)
    substituted in per the original build order.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

EARTH_RADIUS_KM = 6371.0
DISTANCE_THRESHOLD_KM = 300.0
# Original build-order spec was <=300km; empirical sweep (see threshold_sweep)
# showed this fragments the graph into 38 components, largest component only
# 39.3% of nodes. Sweep results (edges / #components / largest / % retained):
#   300km  -> 17628 /  38 / 1495 / 39.3%
#   500km  -> 18138 /  22 / 3250 / 85.4%
#   750km  -> 18370 /  15 / 3365 / 88.4%
#  1000km  -> 18489 /   8 / 3584 / 94.2%
#  1500km  -> 18581 /   6 / 3635 / 95.5%
#  1850km  -> 18626 /   4 / 3639 / 95.6%
#  2500km  -> 18637 /   4 / 3639 / 95.6%
# Plateau begins ~1850km (no further gain to 2500km) -- confirms remaining
# ~4-5% (Great Lakes, Hudson Bay, polar stations, etc.) is a real waterway/
# inland-sea connectivity limit, not a distance-threshold problem.
# 1500km chosen as final: captures 95.5% (nearly all of the plateau's gain)
# while staying meaningfully tighter than the 1850-2500km plateau itself.
FINAL_DISTANCE_THRESHOLD_KM = 1500.0
K_NEIGHBORS = 8  # within your stated 5-10 range; adjust here to sweep


# ---------------------------------------------------------------------------
# Step 1: load WPI, build node table
# ---------------------------------------------------------------------------

def load_wpi_nodes(path: str = f"{RAW_DIR}/UpdatedPub150.csv") -> pd.DataFrame:
    """
    Load WPI and build the node table for graph construction.

    Returns a DataFrame with one row per port (index = wpi_idx, matching the
    original WPI row position) with columns:
      - wpi_id              : World Port Index Number
      - name                : Main Port Name
      - country             : Country Code
      - lat, lon            : coordinates
      - water_body_full     : raw World Water Body string (may be semicolon-delimited)
      - water_body_primary  : first (most specific) component of water_body_full
    """
    wpi = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)

    nodes = pd.DataFrame({
        "wpi_id": wpi["World Port Index Number"],
        "name": wpi["Main Port Name"],
        "country": wpi["Country Code"],
        "lat": wpi["Latitude"],
        "lon": wpi["Longitude"],
        "water_body_full": wpi["World Water Body"],
    })

    # Primary = most specific named water body. Split on ';' first (the main
    # specific->general delimiter), then also split that first component on
    # ',' to handle the rare compound case (5 rows: "Indian Ocean, Java Sea")
    # where two named bodies are comma-joined within the first segment.
    nodes["water_body_primary"] = (
        nodes["water_body_full"]
        .str.split(";").str[0]      # first semicolon-component
        .str.split(",").str[0]      # then first comma-component, if any
        .str.strip()
    )

    nodes.index.name = "wpi_idx"
    return nodes


# ---------------------------------------------------------------------------
# Step 2-3: KNN candidate edges + edge rule (shared water body OR <=300km)
# ---------------------------------------------------------------------------

def build_candidate_edges(nodes: pd.DataFrame, k: int = K_NEIGHBORS,
                           distance_threshold_km: float = DISTANCE_THRESHOLD_KM):
    """
    For each node, find its k nearest neighbors by haversine distance, then
    keep only those neighbor pairs that satisfy the edge rule: same primary
    water body OR distance <= distance_threshold_km.

    Returns a DataFrame of edges: wpi_idx_a, wpi_idx_b, distance_km, same_water_body.
    Edges are deduplicated (a-b and b-a collapsed to one row) since KNN is
    not symmetric -- i is in j's neighbor list does not guarantee j is in i's.
    """
    coords = np.radians(nodes[["lat", "lon"]].values)
    tree = BallTree(coords, metric="haversine")

    n = len(nodes)
    k_query = min(k + 1, n)  # +1 because a point is its own nearest neighbor
    dist, idx = tree.query(coords, k=k_query)
    dist_km = dist * EARTH_RADIUS_KM

    water_body = nodes["water_body_primary"].values
    wpi_idx = nodes.index.values

    edges = []
    for i in range(n):
        for j_pos in range(1, k_query):  # skip j_pos=0 (self)
            j = idx[i, j_pos]
            d = dist_km[i, j_pos]
            same_water_body = (
                pd.notna(water_body[i]) and pd.notna(water_body[j])
                and water_body[i] == water_body[j]
            )
            if same_water_body or d <= distance_threshold_km:
                a, b = wpi_idx[i], wpi_idx[j]
                edges.append({
                    "wpi_idx_a": min(a, b),
                    "wpi_idx_b": max(a, b),
                    "distance_km": d,
                    "same_water_body": same_water_body,
                })

    edge_df = pd.DataFrame(edges)
    edge_df = edge_df.drop_duplicates(subset=["wpi_idx_a", "wpi_idx_b"])
    return edge_df.reset_index(drop=True)

import networkx as nx


def build_graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> nx.Graph:
    """
    Build a NetworkX graph from the node table and candidate edges, then
    restrict to the largest connected component.

    Returns the full graph (all 3805 nodes + candidate edges) AND prints
    diagnostics on component structure -- the caller decides whether to use
    the full graph or the largest-component subgraph, both are returned.
    """
    G = nx.Graph()

    # Add all nodes first (with attributes), even isolated ones -- so isolated
    # nodes are visible in diagnostics rather than silently absent from G.
    for idx, row in nodes.iterrows():
        G.add_node(idx, name=row["name"], country=row["country"],
                   lat=row["lat"], lon=row["lon"],
                   water_body_primary=row["water_body_primary"])

    for _, row in edges.iterrows():
        G.add_edge(row["wpi_idx_a"], row["wpi_idx_b"],
                   distance_km=row["distance_km"],
                   same_water_body=row["same_water_body"])

    return G


def largest_connected_component(G: nx.Graph) -> nx.Graph:
    """
    Restrict G to its largest connected component. Returns a new graph
    (subgraph copy, not a view) containing only those nodes/edges.
    """
    components = list(nx.connected_components(G))
    largest = max(components, key=len)
    return G.subgraph(largest).copy(), components

def print_component_summary(G: nx.Graph, G_largest: nx.Graph, components: list):
    """
    Print a clean, compact connected-component summary -- designed to be
    easy to copy/paste in full, regardless of terminal scrollback length.
    """
    component_sizes = sorted((len(c) for c in components), reverse=True)

    print()
    print("=" * 60)
    print("CONNECTED COMPONENT SUMMARY")
    print("=" * 60)
    print(f"Full graph:              {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Number of components:    {len(components)}")
    print(f"Top 10 component sizes:  {component_sizes[:10]}")
    print(f"Largest component:       {G_largest.number_of_nodes()} nodes, {G_largest.number_of_edges()} edges")
    print(f"Nodes dropped:           {G.number_of_nodes() - G_largest.number_of_nodes()}")
    print(f"Pct of nodes retained:   {G_largest.number_of_nodes() / G.number_of_nodes() * 100:.1f}%")
    print("=" * 60)


def threshold_sweep(nodes: pd.DataFrame, k: int = K_NEIGHBORS,
                     thresholds_km: list = None):
    """
    Re-run edge construction + component analysis across several distance
    thresholds, to see how fragmentation changes as the distance rule loosens.
    Does not modify the global DISTANCE_THRESHOLD_KM -- purely diagnostic.
    """
    if thresholds_km is None:
        thresholds_km = [300, 500, 750, 1000, 1500, 1850, 2500]

    print()
    print("=" * 70)
    print("THRESHOLD SWEEP")
    print("=" * 70)
    print(f"{'Threshold (km)':>15} {'Edges':>8} {'#Components':>12} {'Largest':>10} {'% Retained':>11}")

    for t in thresholds_km:
        edges_t = build_candidate_edges(nodes, k=k, distance_threshold_km=t)
        G_t = build_graph(nodes, edges_t)
        G_largest_t, components_t = largest_connected_component(G_t)
        pct = G_largest_t.number_of_nodes() / G_t.number_of_nodes() * 100
        print(f"{t:>15} {len(edges_t):>8} {len(components_t):>12} "
              f"{G_largest_t.number_of_nodes():>10} {pct:>10.1f}%")

    print("=" * 70)

if __name__ == "__main__":
    nodes = load_wpi_nodes()

    print(f"Total nodes: {len(nodes)}")
    print(f"Unique primary water bodies: {nodes['water_body_primary'].nunique()}")
    print()
    print("Sample rows:")
    print(nodes.head(10).to_string())
    print()

    empty_primary = (
        nodes["water_body_primary"].isna()
        | (nodes["water_body_primary"].str.strip() == "")
    ).sum()
    print(f"Nodes with empty/null primary water body: {empty_primary}")


    # --- Edge construction diagnostics (added on top of node-table check above) ---
    edges = build_candidate_edges(nodes, distance_threshold_km=FINAL_DISTANCE_THRESHOLD_KM)

    print()
    print(f"Total candidate edges: {len(edges)}")
    print(f"  - via shared water body only: {(edges['same_water_body'] & (edges['distance_km'] > DISTANCE_THRESHOLD_KM)).sum()}")
    print(f"  - via distance only (<= {DISTANCE_THRESHOLD_KM}km): {(~edges['same_water_body'] & (edges['distance_km'] <= DISTANCE_THRESHOLD_KM)).sum()}")
    print(f"  - via both: {(edges['same_water_body'] & (edges['distance_km'] <= DISTANCE_THRESHOLD_KM)).sum()}")
    print()

    degree = pd.concat([edges["wpi_idx_a"], edges["wpi_idx_b"]]).value_counts()
    isolated = len(nodes) - len(degree)
    print(f"Nodes with at least 1 edge: {len(degree)} / {len(nodes)}")
    print(f"Nodes with ZERO edges (isolated, not even via KNN): {isolated}")
    print()
    print("Degree distribution summary:")
    print(degree.describe())
    print()
    print("Sample edges:")
    print(edges.head(10).to_string(index=False))


    # --- Connected component analysis (added on top of edge diagnostics above) ---
    G = build_graph(nodes, edges)

    print()
    print(f"Full graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    G_largest, components = largest_connected_component(G)
    component_sizes = sorted((len(c) for c in components), reverse=True)

    print(f"Number of connected components: {len(components)}")
    print(f"Component size distribution (top 10): {component_sizes[:10]}")
    print()
    print(f"Largest component: {G_largest.number_of_nodes()} nodes, {G_largest.number_of_edges()} edges")
    print(f"Nodes dropped (outside largest component): {G.number_of_nodes() - G_largest.number_of_nodes()}")

    dropped = set(G.nodes()) - set(G_largest.nodes())
    if dropped:
        print()
        print("Dropped nodes (outside largest component):")
        print(nodes.loc[list(dropped), ["wpi_id", "name", "country", "water_body_primary"]].to_string())

    print_component_summary(G, G_largest, components)
    threshold_sweep(nodes)