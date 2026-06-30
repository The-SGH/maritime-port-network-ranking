"""
infra.py

Infrastructure feature extraction from WPI. Split out from
feature_engineering.py to keep graph features and infrastructure features
as separate, independently-testable concerns.

Both the original broad attempt and the final curated version are kept here
(not deleted) -- see comment on INFRA_NUMERIC_COLS_FINAL for why the scope
narrowed.
"""

import pandas as pd

# --- Original broad attempt (kept for the record) ---
INFRA_NUMERIC_COLS = [
    "Channel Depth (m)", "Cargo Pier Depth (m)",
    "Maximum Vessel Length (m)", "Maximum Vessel Beam (m)", "Maximum Vessel Draft (m)",
]

INFRA_CATEGORICAL_COLS = [
    "Harbor Size", "Harbor Type",
    "Cranes - Fixed", "Cranes - Mobile", "Cranes - Floating", "Cranes Container",
    "Facilities - Container", "Facilities - Solid Bulk", "Facilities - Liquid Bulk",
    "Facilities - Breakbulk", "Facilities - Ro-Ro",
]


def load_infrastructure_features(wpi_path: str = "data/raw/UpdatedPub150.csv") -> pd.DataFrame:
    """
    Original broad extraction (16 columns). Investigation showed most of
    these are too sparse to carry real signal -- see load_infrastructure_features_final()
    for the curated version actually used downstream.
    """
    wpi = pd.read_csv(wpi_path, encoding="utf-8-sig", low_memory=False)

    infra = wpi[INFRA_NUMERIC_COLS + INFRA_CATEGORICAL_COLS].copy()
    infra.index.name = "wpi_idx"

    for col in INFRA_CATEGORICAL_COLS:
        infra[col] = infra[col].replace(r"^\s*$", pd.NA, regex=True)

    return infra


# --- Final curated scope (actually used downstream) ---
# Investigation (check_infra.py) showed:
#   - Cranes - Floating, Cranes Container, all 5 Facilities - * cols:
#     82-99% "Unknown" placeholder -- not enough real data to be trustworthy.
#   - Maximum Vessel Length/Beam/Draft (m): 76-84% literal 0.0 -- almost
#     certainly a missing-data convention, not real zero-capacity ports.
# Final scope keeps only columns with enough real (non-placeholder) data:
#   - Harbor Size, Harbor Type: 3-5% missing, clean.
#   - Channel Depth (m), Cargo Pier Depth (m): 0% missing, real values.
#   - Cranes - Fixed (63% Unknown), Cranes - Mobile (56% Unknown): over half
#     missing, kept as moderate-quality -- the present 37-44% can still carry
#     some signal, as long as missingness is handled as NaN, not zero-filled.
INFRA_NUMERIC_COLS_FINAL = [
    "Channel Depth (m)", "Cargo Pier Depth (m)",
]

INFRA_CATEGORICAL_COLS_FINAL = [
    "Harbor Size", "Harbor Type",
    "Cranes - Fixed", "Cranes - Mobile",
]


def load_infrastructure_features_final(wpi_path: str = "data/raw/UpdatedPub150.csv") -> pd.DataFrame:
    """
    Final infrastructure feature set, after dropping columns confirmed too
    sparse to carry real signal. "Unknown" -> NaN for categoricals, consistent
    with the water-body cleanup pattern used elsewhere in this project.
    """
    wpi = pd.read_csv(wpi_path, encoding="utf-8-sig", low_memory=False)

    infra = wpi[INFRA_NUMERIC_COLS_FINAL + INFRA_CATEGORICAL_COLS_FINAL].copy()
    infra.index.name = "wpi_idx"

    for col in INFRA_CATEGORICAL_COLS_FINAL:
        infra[col] = infra[col].replace(r"^\s*$", pd.NA, regex=True)
        infra[col] = infra[col].replace("Unknown", pd.NA)

    return infra