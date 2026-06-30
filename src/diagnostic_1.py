# diagnostic_1.py — TEU coverage + CPPI correlation
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

cppi = pd.read_csv("data/processed/cppi_wpi_matches.csv")
cppi = cppi[cppi["match_status"].isin(["auto", "override"])].dropna(subset=["wpi_idx"])
cppi["wpi_idx"] = cppi["wpi_idx"].astype(int)

container = pd.read_csv("data/processed/container_wpi_matches.csv")
container_with_idx = container.dropna(subset=["wpi_idx"])
container_with_idx = container_with_idx.copy()
container_with_idx["wpi_idx"] = container_with_idx["wpi_idx"].astype(int)

print("=== TEU COVERAGE ===")
print(f"CPPI matched ports: {len(cppi)}")
print(f"Container ports total rows: {len(container)}")
print(f"Container ports with wpi_idx: {len(container_with_idx)}")
print(f"CPPI ports also in container: {cppi['wpi_idx'].isin(container_with_idx['wpi_idx']).sum()}")
print(f"CPPI ports NOT in container: {(~cppi['wpi_idx'].isin(container_with_idx['wpi_idx'])).sum()}")

print("\n=== CPPI PORTS MISSING TEU (first 20) ===")
missing = cppi[~cppi["wpi_idx"].isin(container_with_idx["wpi_idx"])][["cppi_name", "cppi_rank"]].sort_values("cppi_rank")
print(missing.head(20).to_string())

print("\n=== FEATURE-CPPI CORRELATIONS ===")
features = pd.read_csv("data/processed/port_features.csv", index_col=0)
cppi_features = features[features.index.isin(cppi["wpi_idx"])].copy()
cppi_features = cppi_features.join(cppi.set_index("wpi_idx")[["cppi_rank"]])

numeric_cols = cppi_features.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "cppi_rank"]

correlations = {}
for col in numeric_cols:
    valid = cppi_features[[col, "cppi_rank"]].dropna()
    if len(valid) > 30:
        r, p = spearmanr(valid[col], valid["cppi_rank"])
        correlations[col] = (r, p, len(valid))

corr_df = pd.DataFrame(correlations, index=["spearman_r", "p_value", "n"]).T
corr_df = corr_df.sort_values("spearman_r", key=abs, ascending=False)
print(corr_df.to_string())