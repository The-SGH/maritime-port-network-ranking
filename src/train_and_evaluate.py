"""
train_and_evaluate.py
----------------------
Model training, evaluation, and comparison for the port performance project.

WHAT THIS FILE DOES (in order):
  1. Loads port_features.csv (target-blind feature table, 3635 ports)
  2. Joins CPPI 2023 rankings (target variable)
  3. Trains 5-fold CV models: Baseline, A1, A2, A3, B, B2
  4. Optuna hyperparameter tuning on Model B
  5. Produces model comparison table
  6. Saves predictions + residuals for SHAP/case-study use

MODELS:
  Baseline : rank ports by wsc_rank ascending (full coverage, no ML)
  Model A1 : graph features (handcrafted) + geographic + infrastructure
  Model A2 : Node2Vec embeddings + geographic + infrastructure
  Model A3 : A1 + A2 combined
  Model B  : best of A + real TEU features (95/369 ports have real TEU,
             rest NaN -- LightGBM handles natively)
  Model B2 : same as B but log1p_TEU replaced with log1p_TEU_imputed
             (real value where available, model-predicted from graph/geo/
             infra structure elsewhere -- see compute_teu_imputation() in
             feature_engineering.py for the circularity caveat)

RESULT (locked, June 2026 run):
  Baseline=0.704, A1=0.45, A2=0.45-0.50 (run-to-run variance, Node2Vec
  stochasticity), A3=0.40-0.49 (same), B=0.62-0.67, B2=0.61-0.62 (ties B,
  does not improve on it -- imputed TEU for 274 ports is a re-encoding of
  features the model already has, not new information; disclosed as an
  honest negative result, not a bug).

TEU COVERAGE NOTE:
  Original WSC source covered 38/374 CPPI ports. Manual patch adds 60 ports
  for ~95 total real TEU. wsc_rank=51 assigned to all non-WSC ports as a
  clean ordinal signal across all 369 ports (this is what makes Baseline
  strong -- full coverage beats sparse real TEU as a naive ranking).

METRIC:
  Primary: Spearman rank correlation
  Secondary: MAE, RMSE
  All reported as mean ± std across 5 CV folds.

SPATIAL LEAKAGE NOTE:
  Standard K-Fold used. Geographic clustering means nearby ports share graph
  features and may appear in both train/test folds. Disclosed as limitation;
  spatial CV noted as future work.

NODE2VEC STABILITY NOTE:
  A2/A3 show meaningful run-to-run variance (A3 ranged 0.40-0.49 across two
  runs on identical code/data) due to Node2Vec's stochastic random walks.
  A1 (deterministic handcrafted features) is more stable run-to-run.
  Worth disclosing rather than cherry-picking the better run.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── paths ─────────────────────────────────────────────────────────────────────
FEATURES_PATH = "data/processed/port_features.csv"
CPPI_PATH = "data/processed/cppi_wpi_matches.csv"
OUTPUT_PREDICTIONS = "data/processed/model_predictions.csv"

# ── feature groups ─────────────────────────────────────────────────────────────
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
    "wsc_rank",
    "is_mega_hub",
    "is_wsc_top50",
]

ECONOMIC_IMPUTED = [
    "log1p_TEU_imputed",
    "teu_is_imputed",
    "wsc_rank",
    "is_mega_hub",
    "is_wsc_top50",
]

MODEL_FEATURES = {
    "A1": GRAPH_HANDCRAFTED + GEOGRAPHIC + INFRASTRUCTURE,
    "A2": GRAPH_NODE2VEC + GEOGRAPHIC + INFRASTRUCTURE,
    "A3": GRAPH_HANDCRAFTED + GRAPH_NODE2VEC + GEOGRAPHIC + INFRASTRUCTURE,
    "B":  GRAPH_HANDCRAFTED + GRAPH_NODE2VEC + GEOGRAPHIC + INFRASTRUCTURE + ECONOMIC,
    "B2": GRAPH_HANDCRAFTED + GRAPH_NODE2VEC + GEOGRAPHIC + INFRASTRUCTURE + ECONOMIC_IMPUTED,
}

# ── categorical encoding ───────────────────────────────────────────────────────
HARBOR_SIZE_ORDER = ["Very Small", "Small", "Medium", "Large"]
HARBOR_TYPE_ORDER = [
    "Open Roadstead", "River (Natural)", "River (Dredged)",
    "Coastal (Natural)", "Coastal (Breakwater)", "Tidally Restricted",
    "Lake or Canal",
]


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
        df["is_mega_hub"] = df["is_mega_hub"].fillna(0).astype(int)
    if "is_wsc_top50" in df.columns:
        df["is_wsc_top50"] = df["is_wsc_top50"].fillna(0).astype(int)
    if "teu_is_imputed" in df.columns:
        df["teu_is_imputed"] = df["teu_is_imputed"].fillna(0).astype(int)
    return df


# ── data loading ───────────────────────────────────────────────────────────────
def load_modeling_data():
    features = pd.read_csv(FEATURES_PATH, index_col=0)
    features.index.name = "wpi_idx"

    cppi = pd.read_csv(CPPI_PATH)
    cppi = cppi[cppi["match_status"].isin(["auto", "override"])]
    cppi = cppi.dropna(subset=["wpi_idx"])
    cppi["wpi_idx"] = cppi["wpi_idx"].astype(int)
    cppi = cppi[["wpi_idx", "cppi_rank", "cppi_name"]].set_index("wpi_idx")

    modeling_df = features.join(cppi, how="inner")
    modeling_df = encode_categoricals(modeling_df)

    print(f"Modeling dataset: {len(modeling_df)} ports")
    print(f"CPPI rank range: {modeling_df['cppi_rank'].min()} - {modeling_df['cppi_rank'].max()}")
    print(f"TEU available for: {modeling_df['log1p_TEU'].notna().sum()} ports")
    if "teu_is_imputed" in modeling_df.columns:
        print(f"TEU imputed for: {int(modeling_df['teu_is_imputed'].sum())} ports")
    print(f"WSC top-50:   {modeling_df['is_wsc_top50'].sum()} ports")
    print(f"wsc_rank=51 (non-WSC): {(modeling_df['wsc_rank'] == 51).sum()} ports")
    return modeling_df


# ── metrics ────────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    spearman, _ = spearmanr(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return {"spearman": spearman, "mae": mae, "rmse": rmse}


# ── default LightGBM params (conservative for ~369 rows) ──────────────────────
LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": -1,
}


# ── baseline ───────────────────────────────────────────────────────────────────
def run_baseline(df: pd.DataFrame) -> dict:
    """
    Rank ports by wsc_rank ascending (lower rank = bigger port = should
    perform better on CPPI). All ports have wsc_rank (51 for non-WSC).
    """
    pred_rank = df["wsc_rank"].rank(ascending=True)
    spearman, _ = spearmanr(df["cppi_rank"], pred_rank)
    print(f"Baseline (WSC rank only): Spearman = {spearman:.4f}")
    return {"model": "Baseline", "spearman_mean": spearman, "spearman_std": 0.0,
            "mae_mean": None, "rmse_mean": None}


# ── CV model ───────────────────────────────────────────────────────────────────
def run_cv_model(df: pd.DataFrame, feature_cols: list,
                 model_name: str, params: dict = None,
                 n_splits: int = 5) -> dict:
    params = params or LGBM_PARAMS
    available_cols = [c for c in feature_cols if c in df.columns]
    missing = set(feature_cols) - set(available_cols)
    if missing:
        print(f"  [{model_name}] {len(missing)} cols missing: {list(missing)[:5]}")

    X = df[available_cols].values
    y = df["cppi_rank"].values

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_metrics = []
    oof_preds = np.zeros(len(df))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(period=-1)],
        )
        val_pred = model.predict(X_val)
        oof_preds[val_idx] = val_pred
        fold_metrics.append(compute_metrics(y_val, val_pred))

    spearman_scores = [m["spearman"] for m in fold_metrics]
    result = {
        "model": model_name,
        "spearman_mean": np.mean(spearman_scores),
        "spearman_std": np.std(spearman_scores),
        "mae_mean": np.mean([m["mae"] for m in fold_metrics]),
        "rmse_mean": np.mean([m["rmse"] for m in fold_metrics]),
        "oof_preds": oof_preds,
        "feature_cols": available_cols,
    }
    print(f"  [{model_name}] Spearman: {result['spearman_mean']:.4f} ± "
          f"{result['spearman_std']:.4f}  |  MAE: {result['mae_mean']:.1f}  |  "
          f"RMSE: {result['rmse_mean']:.1f}")
    return result


# ── Optuna tuning for Model B ──────────────────────────────────────────────────
def tune_model_b(df: pd.DataFrame, feature_cols: list,
                 n_trials: int = 50, n_splits: int = 5) -> dict:
    """
    Optuna hyperparameter search for Model B.
    Optimizes mean Spearman across 5 CV folds.
    """
    available_cols = [c for c in feature_cols if c in df.columns]
    X = df[available_cols].values
    y = df["cppi_rank"].values
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "objective": "regression",
            "metric": "rmse",
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 31),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        }
        fold_spearmans = []
        for train_idx, val_idx in kf.split(X):
            model = lgb.LGBMRegressor(**params)
            model.fit(
                X[train_idx], y[train_idx],
                eval_set=[(X[val_idx], y[val_idx])],
                callbacks=[lgb.early_stopping(50, verbose=False),
                           lgb.log_evaluation(period=-1)],
            )
            pred = model.predict(X[val_idx])
            s, _ = spearmanr(y[val_idx], pred)
            fold_spearmans.append(s)
        return np.mean(fold_spearmans)

    print(f"  [B-tuned] Running Optuna ({n_trials} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    print(f"  [B-tuned] Best Spearman: {study.best_value:.4f} | "
          f"Params: {study.best_params}")
    return study.best_params


# ── results table ──────────────────────────────────────────────────────────────
def print_results_table(results: list):
    print()
    print("=" * 75)
    print("MODEL COMPARISON TABLE")
    print("=" * 75)
    print(f"{'Model':<14} {'Spearman (mean)':<18} {'Spearman (std)':<16} "
          f"{'MAE':<10} {'RMSE':<10}")
    print("-" * 75)
    for r in results:
        mae = f"{r['mae_mean']:.1f}" if r["mae_mean"] is not None else "—"
        rmse = f"{r['rmse_mean']:.1f}" if r["rmse_mean"] is not None else "—"
        print(f"{r['model']:<14} {r['spearman_mean']:<18.4f} "
              f"{r['spearman_std']:<16.4f} {mae:<10} {rmse:<10}")
    print("=" * 75)

    a_models = [r for r in results if r["model"] in ("A1", "A2", "A3")]
    b_candidates = [r for r in results if r["model"] in ("B", "B-tuned", "B2")]

    if a_models and b_candidates:
        best_a = max(a_models, key=lambda r: r["spearman_mean"])
        best_b = max(b_candidates, key=lambda r: r["spearman_mean"])
        gap = best_b["spearman_mean"] - best_a["spearman_mean"]

        print()
        print("FINDING 1 (A1 vs A2 -- handcrafted vs learned graph features):")
        a1 = next((r for r in results if r["model"] == "A1"), None)
        a2 = next((r for r in results if r["model"] == "A2"), None)
        if a1 and a2:
            n2v_gap = a2["spearman_mean"] - a1["spearman_mean"]
            print(f"  Node2Vec {'outperforms' if n2v_gap > 0 else 'underperforms'} "
                  f"handcrafted centrality by {abs(n2v_gap):.4f} Spearman "
                  f"(A2={a2['spearman_mean']:.4f} vs A1={a1['spearman_mean']:.4f})")

        print()
        print("FINDING 2 (best-A vs best-B -- structural vs structural+economic):")
        direction = "improves" if gap > 0 else "does not improve"
        magnitude = ("substantially" if gap > 0.05
                     else "meaningfully" if gap > 0.02
                     else "modestly" if gap > 0.01
                     else "negligibly")
        print(f"  Model {best_b['model']} {direction} over {best_a['model']} by "
              f"{abs(gap):.4f} Spearman ({best_b['model']}={best_b['spearman_mean']:.4f} "
              f"vs {best_a['model']}={best_a['spearman_mean']:.4f})")
        print(f"  Economic scale (TEU/WSC rank) {magnitude} adds explanatory "
              f"power beyond structural network position.")

        b_real = next((r for r in results if r["model"] == "B"), None)
        b2 = next((r for r in results if r["model"] == "B2"), None)
        if b_real and b2:
            print()
            print("FINDING 3 (B vs B2 -- real TEU vs TEU imputed from structure):")
            b2_gap = b2["spearman_mean"] - b_real["spearman_mean"]
            verdict = ("improves on" if b2_gap > 0.01
                       else "ties" if abs(b2_gap) <= 0.01
                       else "underperforms")
            print(f"  B2 {verdict} B by {b2_gap:+.4f} Spearman "
                  f"(B={b_real['spearman_mean']:.4f} vs B2={b2['spearman_mean']:.4f})")
            print(f"  Imputing TEU from graph/geo/infra structure for the "
                  f"{int((1 - 95/369) * 369)} ports lacking real data does not "
                  f"meaningfully add signal beyond what B already has -- the "
                  f"imputed values are a re-encoding of features the model "
                  f"can already see, not new information.")


# ── save predictions ───────────────────────────────────────────────────────────
def save_predictions(df: pd.DataFrame, best_result: dict):
    out = df[["cppi_name", "cppi_rank"]].copy()
    out["predicted_rank"] = best_result["oof_preds"]
    out["residual"] = out["predicted_rank"] - out["cppi_rank"]
    out = out.sort_values("residual", ascending=False)
    out.to_csv(OUTPUT_PREDICTIONS, index=True)
    print(f"\nPredictions saved: {OUTPUT_PREDICTIONS}")
    print("\nTop 10 structurally strong, underperforming ports:")
    print(out.head(10)[["cppi_name", "cppi_rank", "predicted_rank", "residual"]].to_string())
    print("\nTop 10 outperforming their structural position:")
    print(out.tail(10)[["cppi_name", "cppi_rank", "predicted_rank", "residual"]].to_string())


# ── main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading modeling data...")
    df = load_modeling_data()

    print()
    print("=" * 75)
    print("TRAINING MODELS")
    print("=" * 75)

    baseline_result = run_baseline(df)
    results = [baseline_result]

    for model_name, feature_cols in MODEL_FEATURES.items():
        print(f"\nTraining {model_name}...")
        result = run_cv_model(df, feature_cols, model_name)
        results.append(result)

    # Optuna tuning on Model B (real TEU)
    print("\nTuning Model B...")
    best_params = tune_model_b(df, MODEL_FEATURES["B"])
    best_params.update({"objective": "regression", "metric": "rmse",
                        "random_state": 42, "verbose": -1, "n_jobs": -1})
    print("Running tuned Model B with best params...")
    b_tuned = run_cv_model(df, MODEL_FEATURES["B"], "B-tuned", params=best_params)
    results.append(b_tuned)

    print_results_table(results)

    # Save predictions from the best B-family model
    b_candidates = [r for r in results if r["model"] in ("B", "B-tuned", "B2")]
    best_b_result = max(b_candidates, key=lambda r: r["spearman_mean"])
    print(f"\nUsing {best_b_result['model']} (best B-family model) for saved predictions.")
    save_predictions(df, best_b_result)