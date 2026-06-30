"""
explain.py
-----------
SHAP analysis and case studies for Model B (full model).

WHAT THIS FILE DOES:
  1. Retrains Model B on the full dataset (no CV split) for SHAP stability
     analysis across CV folds, then on full data for final feature importance
  2. Produces SHAP summary plot (global feature importance)
  3. Produces SHAP stability analysis -- feature rank variance across CV folds
  4. Case study 1: Singapore -- expected strong performer, verify model agrees
  5. Case study 2: Residual-based -- structurally strong but underperforming port
     (highest positive residual from model_predictions.csv)
  6. Regional residual heatmap -- mean residual by water body / region
     Geographic clustering of residuals = evidence country-level friction
     matters beyond network structure

WHY SHAP ON MODEL B ONLY:
  Model B is the full model (graph + geography + infra + economic features).
  SHAP on A-models would be less interesting -- they're missing the economic
  features that dominate the explanation. The A-vs-B story is told by the
  metrics table, not SHAP.

RESIDUAL SIGN CONVENTION (from train_and_evaluate.py):
  residual = predicted_rank - actual_rank
  Positive residual: model predicted WORSE rank than actual
    -> port is outperforming its structural/economic profile
    -> "structurally weak but operationally strong" (e.g. Savannah, Manila)
  Negative residual: model predicted BETTER rank than actual
    -> port is underperforming its structural/economic profile
    -> "structurally strong but operationally weak" -- the interesting story
"""

import os
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
import matplotlib
matplotlib.use("Agg")   # non-interactive backend -- avoids tkinter issues on Windows
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────────────
FEATURES_PATH   = "data/processed/port_features.csv"
CPPI_PATH       = "data/processed/cppi_wpi_matches.csv"
PREDICTIONS_PATH = "data/processed/model_predictions.csv"
PLOTS_DIR       = "outputs/plots"

os.makedirs(PLOTS_DIR, exist_ok=True)

# ── replicate feature definitions from train_and_evaluate.py ─────────────────
# Kept here explicitly rather than importing -- explain.py should be
# self-contained for reproducibility.

GRAPH_HANDCRAFTED = [
    "degree",
    "betweenness_centrality",
    "closeness_centrality",
    "clustering_coefficient",
    "eigenvector_centrality",
    "betweenness_centrality_weighted",
    "closeness_centrality_weighted",
]

GRAPH_NODE2VEC = [f"n2v_{i}" for i in range(16)]

GEOGRAPHIC = [
    "lat",
    "lon",
    "abs_lat",
    "dist_to_nearest_megahub_km",
    "regional_port_density_500km",
    "regional_port_density_200km",
]

INFRASTRUCTURE = [
    "Channel Depth (m)",
    "Cargo Pier Depth (m)",
    "Harbor Size",
    "Harbor Type",
    "Cranes - Fixed",
    "Cranes - Mobile",
]

ECONOMIC = [
    "log1p_TEU",
    "is_mega_hub",
    "wsc_rank",
    "is_wsc_top50",
]

MODEL_B_FEATURES = (
    GRAPH_HANDCRAFTED + GRAPH_NODE2VEC + GEOGRAPHIC + INFRASTRUCTURE + ECONOMIC
)

HARBOR_SIZE_ORDER = ["Very Small", "Small", "Medium", "Large"]
HARBOR_TYPE_ORDER = [
    "Open Roadstead", "River (Natural)", "River (Basins)", "River (Tide Gates)",
    "River (Dredged)", "Canal or Lake", "Coastal (Natural)", "Coastal (Breakwater)",
    "Coastal (Tide Gates)", "Tidally Restricted", "Typhoon Harbor",
]

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": -1,
}


# ── data loading ──────────────────────────────────────────────────────────────

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    size_map = {v: i for i, v in enumerate(HARBOR_SIZE_ORDER)}
    df["Harbor Size"] = df["Harbor Size"].map(size_map)
    type_map = {v: i for i, v in enumerate(HARBOR_TYPE_ORDER)}
    df["Harbor Type"] = df["Harbor Type"].map(type_map)
    crane_map = {"None": 0, "Unknown": 1, "Y": 2}
    for col in ["Cranes - Fixed", "Cranes - Mobile"]:
        if col in df.columns:
            df[col] = df[col].map(crane_map)
    if "is_mega_hub" in df.columns:
        df["is_mega_hub"] = df["is_mega_hub"].fillna(False).astype(int)
    return df


def load_modeling_data():
    features = pd.read_csv(FEATURES_PATH, index_col=0)
    features.index.name = "wpi_idx"

    cppi = pd.read_csv(CPPI_PATH)
    cppi = cppi[cppi["match_status"].isin(["auto", "override"])]
    cppi = cppi.dropna(subset=["wpi_idx"])
    cppi["wpi_idx"] = cppi["wpi_idx"].astype(int)
    cppi = cppi[["wpi_idx", "cppi_rank", "cppi_name"]].set_index("wpi_idx")

    df = features.join(cppi, how="inner")
    df = encode_categoricals(df)
    return df


# ── SHAP stability across CV folds ────────────────────────────────────────────

def shap_stability_across_folds(df: pd.DataFrame, feature_cols: list,
                                  n_splits: int = 5) -> pd.DataFrame:
    """
    Run SHAP on each CV fold's validation set.
    Returns DataFrame: feature x fold, value = mean |SHAP| for that fold.
    Used to assess whether feature importance rankings are stable.
    """
    X = df[feature_cols].values
    y = df["cppi_rank"].values
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_importances = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y[train_idx]

        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(X_train, y_train,
                  eval_set=[(X_val, y[val_idx])],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                             lgb.log_evaluation(period=-1)])

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_val)
        mean_abs = np.abs(shap_vals).mean(axis=0)
        fold_importances.append(mean_abs)
        print(f"  Fold {fold+1}/{n_splits} done")

    stability_df = pd.DataFrame(
        fold_importances,
        columns=feature_cols,
        index=[f"fold_{i+1}" for i in range(n_splits)]
    ).T
    stability_df["mean"] = stability_df.mean(axis=1)
    stability_df["std"] = stability_df.std(axis=1)
    stability_df["cv"] = stability_df["std"] / stability_df["mean"]  # coeff of variation
    stability_df = stability_df.sort_values("mean", ascending=False)
    return stability_df


# ── full-data model for SHAP summary + case studies ──────────────────────────

def train_full_model(df: pd.DataFrame, feature_cols: list) -> tuple:
    """
    Train Model B on full dataset (no holdout).
    Used for SHAP summary plot and case study waterfall plots only --
    NOT for reporting performance metrics (those come from CV in train_and_evaluate.py).
    """
    X = df[feature_cols].values
    y = df["cppi_rank"].values

    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    expected_value = explainer.expected_value

    return model, explainer, shap_values, expected_value


# ── plot 1: SHAP summary (beeswarm) ──────────────────────────────────────────

def plot_shap_summary(shap_values: np.ndarray, X: pd.DataFrame,
                       top_n: int = 20):
    """
    Beeswarm plot of top-N features by mean |SHAP|.
    Each dot = one port, color = feature value (red=high, blue=low).
    """
    print("Plotting SHAP summary (beeswarm)...")
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X,
        max_display=top_n,
        show=False,
        plot_type="dot",
    )
    plt.title("Model B — SHAP Feature Importance (Top 20)", fontsize=13, pad=12)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "shap_summary_beeswarm.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── plot 2: SHAP stability bar chart ─────────────────────────────────────────

def plot_shap_stability(stability_df: pd.DataFrame, top_n: int = 15):
    """
    Bar chart of top-N features by mean |SHAP|, with error bars = std across folds.
    Features with low CV (stable) vs high CV (unstable) are visually distinguished.
    """
    print("Plotting SHAP stability...")
    top = stability_df.head(top_n).copy()

    colors = ["#2196F3" if cv < 0.3 else "#FF9800" if cv < 0.6 else "#F44336"
              for cv in top["cv"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(top)), top["mean"], xerr=top["std"],
                   color=colors, alpha=0.85, capsize=3, height=0.6)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value| across CV folds", fontsize=10)
    ax.set_title("Model B — SHAP Feature Importance Stability\n"
                 "(error bars = std across 5 folds)", fontsize=12)

    legend_patches = [
        mpatches.Patch(color="#2196F3", label="Stable (CV < 0.3)"),
        mpatches.Patch(color="#FF9800", label="Moderate (CV 0.3–0.6)"),
        mpatches.Patch(color="#F44336", label="Unstable (CV > 0.6)"),
    ]
    ax.legend(handles=legend_patches, fontsize=8, loc="lower right")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "shap_stability.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── plot 3: waterfall plot for a single port ──────────────────────────────────

def plot_waterfall(port_name: str, port_idx: int, df: pd.DataFrame,
                    feature_cols: list, shap_values: np.ndarray,
                    expected_value: float, filename: str):
    """
    SHAP waterfall plot for a single port.
    Shows which features pushed the predicted rank up or down from the base rate.
    """
    print(f"Plotting waterfall for {port_name}...")
    row_pos = df.index.get_loc(port_idx)

    explanation = shap.Explanation(
        values=shap_values[row_pos],
        base_values=expected_value,
        data=df[feature_cols].iloc[row_pos].values,
        feature_names=feature_cols,
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.waterfall_plot(explanation, max_display=15, show=False)
    plt.title(f"SHAP Waterfall — {port_name}", fontsize=12, pad=10)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── plot 4: regional residual heatmap ────────────────────────────────────────

def plot_regional_residuals(df: pd.DataFrame):
    """
    Mean residual by broad geographic region (derived from lat/lon bins).
    Positive mean residual = region outperforms model predictions (good ops).
    Negative mean residual = region underperforms model predictions (ops gap).

    Geographic clustering of residuals = evidence that country-level factors
    (governance, labor, customs) matter beyond network structure and TEU.
    This is the key methodological finding that motivates future work
    (adding country-level controls).
    """
    print("Plotting regional residual heatmap...")

    preds = pd.read_csv(PREDICTIONS_PATH, index_col=0)
    preds.index = preds.index.astype(int)

    plot_df = df[["lat", "lon", "cppi_name"]].join(
        preds[["residual"]], how="inner"
    )

    def assign_region(row):
        lat, lon = row["lat"], row["lon"]
        if lat > 35 and -10 < lon < 40:
            return "Northern Europe"
        elif 30 < lat <= 50 and 40 < lon < 65:
            return "Middle East / Black Sea"
        elif lat > 20 and 60 < lon < 145:
            return "East Asia"
        elif 0 < lat <= 30 and 60 < lon < 100:
            return "South Asia"
        elif -10 < lat <= 20 and 60 < lon < 145:
            return "SE Asia"
        elif lat > 20 and -130 < lon < -60:
            return "North America"
        elif lat <= 20 and -90 < lon < -60:
            return "Central America / Caribbean"
        elif lat < -10 and lon < 0:
            return "South America (Atlantic)"
        elif lat < -10 and lon > 0:
            return "Africa / Indian Ocean"
        elif -35 < lat <= 35 and -20 < lon < 55:
            return "Africa (West/East)"
        elif lat > 55:
            return "Arctic / High Latitude"
        else:
            return "Other"

    plot_df["region"] = plot_df.apply(assign_region, axis=1)
    region_stats = (plot_df.groupby("region")["residual"]
                    .agg(["mean", "std", "count"])
                    .sort_values("mean", ascending=True))

    # Filter to regions with enough ports for a meaningful signal
    region_stats = region_stats[region_stats["count"] >= 5]

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = ["#F44336" if m < 0 else "#4CAF50" for m in region_stats["mean"]]
    bars = ax.barh(region_stats.index, region_stats["mean"],
                   xerr=region_stats["std"] / np.sqrt(region_stats["count"]),
                   color=colors, alpha=0.85, capsize=4, height=0.6)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Mean residual (predicted rank − actual rank)", fontsize=10)
    ax.set_title("Regional Residual Analysis — Model B\n"
                 "Positive = ports outperform predictions | "
                 "Negative = ports underperform predictions",
                 fontsize=11)

    # Annotate count
    for i, (region, row) in enumerate(region_stats.iterrows()):
        ax.text(region_stats["mean"].max() * 1.02, i,
                f"n={int(row['count'])}", va="center", fontsize=8, color="gray")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "regional_residuals.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    print("\nRegional residual summary:")
    print(region_stats.to_string())
    return region_stats


# ── case study logic ──────────────────────────────────────────────────────────

def print_case_study(port_name: str, port_idx: int, df: pd.DataFrame,
                      feature_cols: list, shap_values: np.ndarray,
                      expected_value: float):
    """
    Print a narrative case study for a single port:
    - Actual vs predicted CPPI rank
    - Top features pushing rank up/down
    - Interpretation
    """
    row_pos = df.index.get_loc(port_idx)
    row = df.iloc[row_pos]
    shap_row = shap_values[row_pos]

    pred_rank = expected_value + shap_row.sum()
    actual_rank = row["cppi_rank"]
    residual = pred_rank - actual_rank

    print(f"\n{'='*60}")
    print(f"CASE STUDY: {port_name}")
    print(f"{'='*60}")
    print(f"  Actual CPPI rank:    {int(actual_rank)} (lower = better performer)")
    print(f"  Predicted rank:      {pred_rank:.1f}")
    print(f"  Residual:            {residual:+.1f}")
    if residual > 20:
        print(f"  Interpretation:      Model expected worse performance than observed")
        print(f"                       -> Port OUTPERFORMS its structural/economic profile")
    elif residual < -20:
        print(f"  Interpretation:      Model expected better performance than observed")
        print(f"                       -> Port UNDERPERFORMS its structural/economic profile")
    else:
        print(f"  Interpretation:      Model prediction close to actual (well-explained port)")

    # Top features by |SHAP|
    feature_shap = list(zip(feature_cols, shap_row))
    feature_shap.sort(key=lambda x: abs(x[1]), reverse=True)

    print(f"\n  Top 10 features driving prediction:")
    print(f"  {'Feature':<38} {'SHAP':>8}  {'Direction'}")
    print(f"  {'-'*60}")
    for feat, sv in feature_shap[:10]:
        direction = "↑ rank (worse)" if sv > 0 else "↓ rank (better)"
        print(f"  {feat:<38} {sv:>+8.2f}  {direction}")

    print(f"\n  Base rate (avg predicted rank): {expected_value:.1f}")
    print(f"  Final prediction:               {pred_rank:.1f}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading data...")
    df = load_modeling_data()

    # Filter to available features
    feature_cols = [c for c in MODEL_B_FEATURES if c in df.columns]
    missing = set(MODEL_B_FEATURES) - set(feature_cols)
    if missing:
        print(f"Warning: {len(missing)} features missing from table: {list(missing)[:5]}")

    X_df = df[feature_cols]

    # ── SHAP stability across CV folds ────────────────────────────────────────
    print("\n" + "="*60)
    print("SHAP STABILITY ANALYSIS (5-fold CV)")
    print("="*60)
    stability_df = shap_stability_across_folds(df, feature_cols)
    print("\nTop 15 features by mean |SHAP| across folds:")
    print(stability_df.head(15)[["mean", "std", "cv"]].round(4).to_string())
    plot_shap_stability(stability_df)

    # ── Full-data model for summary + case studies ────────────────────────────
    print("\n" + "="*60)
    print("TRAINING FULL MODEL (for SHAP summary + case studies)")
    print("="*60)
    model, explainer, shap_values, expected_value = train_full_model(df, feature_cols)
    print(f"Expected value (base rate): {expected_value:.1f}")

    # ── SHAP summary plot ─────────────────────────────────────────────────────
    plot_shap_summary(shap_values, X_df)

    # ── Case study 1: Singapore ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("CASE STUDY 1: SINGAPORE")
    print("="*60)
    # Singapore is wpi_idx=403 (Keppel) from entity matching
    singapore_idx = 403
    if singapore_idx in df.index:
        print_case_study("Singapore (Keppel)", singapore_idx, df,
                         feature_cols, shap_values, expected_value)
        plot_waterfall("Singapore (Keppel)", singapore_idx, df,
                       feature_cols, shap_values, expected_value,
                       "waterfall_singapore.png")
    else:
        print("Singapore (wpi_idx=403) not in modeling dataset -- not in CPPI matched set")
        # Find it by name
        sg_match = df[df["cppi_name"].str.contains("SINGAPORE", case=False, na=False)]
        if not sg_match.empty:
            singapore_idx = sg_match.index[0]
            print(f"Found Singapore at wpi_idx={singapore_idx}")
            print_case_study("Singapore", singapore_idx, df,
                             feature_cols, shap_values, expected_value)
            plot_waterfall("Singapore", singapore_idx, df,
                           feature_cols, shap_values, expected_value,
                           "waterfall_singapore.png")

    # ── Case study 2: highest positive residual (underperforming port) ────────
    print("\n" + "="*60)
    print("CASE STUDY 2: STRUCTURALLY STRONG, OPERATIONALLY UNDERPERFORMING")
    print("="*60)
    preds = pd.read_csv(PREDICTIONS_PATH, index_col=0)
    preds.index = preds.index.astype(int)

    # Highest NEGATIVE residual = model predicted much better than actual
    # = port underperforms its structural/economic profile
    underperformers = preds[preds["residual"] < 0].sort_values("residual")
    print("\nTop underperformers (structurally strong, operationally weak):")
    print(underperformers.head(10)[["cppi_name", "cppi_rank",
                                     "predicted_rank", "residual"]].to_string())

    # Pick the most dramatic underperformer that's in the modeling dataset
    for candidate_idx in underperformers.index:
        if candidate_idx in df.index:
            case2_idx = candidate_idx
            case2_name = preds.loc[candidate_idx, "cppi_name"]
            break

    print(f"\nSelected: {case2_name} (wpi_idx={case2_idx})")
    print_case_study(case2_name, case2_idx, df,
                     feature_cols, shap_values, expected_value)
    plot_waterfall(case2_name, case2_idx, df,
                   feature_cols, shap_values, expected_value,
                   "waterfall_case2_underperformer.png")

    # ── Regional residual heatmap ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("REGIONAL RESIDUAL ANALYSIS")
    print("="*60)
    region_stats = plot_regional_residuals(df)

    print("\n" + "="*60)
    print("EXPLAIN.PY COMPLETE")
    print("="*60)
    print(f"Plots saved to: {PLOTS_DIR}/")
    print("  shap_summary_beeswarm.png")
    print("  shap_stability.png")
    print("  waterfall_singapore.png")
    print("  waterfall_case2_underperformer.png")
    print("  regional_residuals.png")