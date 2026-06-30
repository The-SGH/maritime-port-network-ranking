"""
container_ports_matching.py
----------------------------
Second matching pass: List_of_busiest_container_ports.csv <-> WPI (UpdatedPub150.csv).
Kept alongside entity_matching.py (CPPI<->WPI) per project convention — not merged.

Key design decisions (documented as methodology, not cleaning):
- 4 dual-facility ports split on ' / ', each half matched independently;
  full complex TEU assigned to both halves (conservative — mega-hub status
  applies to both facilities in practice).
- TEU walk-back: if 2019 null, use most recent non-null year <= 2019.
  Tanjung Perak: all years null -> TEU_value=NaN, TEU_year=NaN (kept, not dropped;
  LightGBM handles missingness natively).
- TEU values are comma-formatted strings in source CSV — stripped before cast.
- auto_accept_threshold=75.0 (stricter than CPPI pass at 60.0) — only 50 ports,
  manual audit is cheap, false positives are costly for TEU features.
- CONFIRMED_NO_MATCH ports kept in output with TEU but wpi_idx=None;
  they contribute TEU features but no graph features in the joined table.

Suspicious auto-matches caught and overridden (would have been wrong):
- Suzhou -> Fuzhou (different city entirely) -> CONFIRMED_NO_MATCH
- Santos -> General Santos, Philippines (wrong country) -> CONFIRMED_NO_MATCH
- Port Said -> Umm Said, Qatar (wrong country) -> CONFIRMED_NO_MATCH
- New Jersey -> Jersey City (acceptable — same port complex, kept)

Score scale note: same as entity_matching.py — boosted scores can exceed 100
(raw 0-100 + fixed substring bonus). Not a bug.
"""

import re
import os
import pandas as pd
import numpy as np
from rapidfuzz import fuzz, utils

# ── paths ────────────────────────────────────────────────────────────────────
RAW_DIR = r"C:\Data\CV Projects\shipping\data\raw"
PROCESSED_DIR = r"C:\Data\CV Projects\shipping\data\processed"

CONTAINER_CSV = os.path.join(RAW_DIR, "List_of_busiest_container_ports.csv")
WPI_CSV = os.path.join(RAW_DIR, "UpdatedPub150.csv")
OUTPUT_CSV = os.path.join(PROCESSED_DIR, "container_wpi_matches.csv")

# ── constants ────────────────────────────────────────────────────────────────
TEU_YEARS = [str(y) for y in range(2019, 2003, -1)]

AUTO_ACCEPT_THRESHOLD = 75.0
SUBSTRING_BOOST = 20.0
DUAL_FACILITY_SEPARATOR = " / "
MEGA_HUB_N = 10

# ── manual overrides ─────────────────────────────────────────────────────────
# Format: {container_port_name: (wpi_idx, wpi_name, reason)}
# wpi_idx=None means look up by wpi_name string at runtime.

MANUAL_OVERRIDES = {
    "Singapore": (403, "Keppel - (East Singapore)",
                  "Many-to-one: Singapore spans multiple WPI entries; Keppel chosen as "
                  "historic core container terminal, consistent with CPPI pass"),

    "Shenzhen": (3199, "Yantian",
             "Shenzhen port complex spans Yantian/Shekou/Chiwan; Yantian chosen as "
             "largest container terminal, confirmed at wpi_idx=3199"),

    "Kaohsiung": (3460, "Kao-Hsiung",
                "WPI uses old Wade-Giles romanisation 'Kao-Hsiung'; fuzzy score "
                "insufficient due to romanisation gap"),

    "Ningbo-Zhoushan": (None, "Ningbo",
                        "WPI uses 'Ningbo' only; compound name causes low raw score"),

    "Jebel Ali": (1299, "Mina Jabal Ali",
                  "WPI uses Arabic transliteration; confirmed at wpi_idx=1299"),

    "Saigon": (3288, "Thanh Ho Chi Minh",
               "WPI uses modern Vietnamese name; Saigon is historical"),

    "Nhava Sheva": (1130, "Jawaharlal Nehru Port (Nhava Shiva)",
                    "WPI uses formal port authority name; confirmed at wpi_idx=1130"),

    "Abu Dhabi": (1453, "Abu Zaby",
                  "WPI uses Arabic transliteration; confirmed at wpi_idx=1453"),

    "Tanger-Med": (None, "Tanger",
                   "Hyphen vs space; WPI uses 'Tanger' without suffix"),

    "Laem Chabang": (None, "Laem Chabang",
                     "Pre-confirmed exact match"),
}

# ── confirmed no-match ───────────────────────────────────────────────────────
# Verified absent from WPI via direct Main Port Name search.
# Kept in output with TEU features but wpi_idx=None.

CONFIRMED_NO_MATCH = [
    "Suzhou",       # Taicang (other half) matched; Suzhou absent from WPI
    "Santos",       # WPI 'General Santos' is Philippines — wrong country
    "Port Said",    # WPI 'Umm Said' is Qatar — wrong country
    "Salalah",      # 0 hits on direct search
    "Tanjung Perak",  # all TEU years null; WPI has Tanjung Pelepas (different port)
    "Tanjung Priok",  # absent from WPI — consistent with CPPI pass CONFIRMED_NO_MATCH
]

GENERIC_SUFFIXES = [
    " harbour", " harbor", " port", " terminal",
    " new port", " international",
]


# ── TEU utilities ─────────────────────────────────────────────────────────────

def parse_teu(val) -> float:
    if pd.isnull(val):
        return np.nan
    try:
        return float(str(val).replace(",", "").strip())
    except ValueError:
        return np.nan


def extract_teu(row) -> tuple:
    for yr in TEU_YEARS:
        val = parse_teu(row.get(yr, np.nan))
        if not np.isnan(val):
            return val, int(yr)
    return np.nan, np.nan


# ── normalisation + scoring ───────────────────────────────────────────────────

def normalise(name: str) -> str:
    s = name.lower().strip()
    for suf in sorted(GENERIC_SUFFIXES, key=len, reverse=True):
        if s.endswith(suf):
            s = s[:-len(suf)].strip()
            break
    return re.sub(r"\s+", " ", s).strip()


def score_pair(query: str, candidate: str) -> float:
    base = fuzz.token_set_ratio(query, candidate, processor=utils.default_process)
    q_norm = normalise(query)
    c_norm = normalise(candidate)
    boost = SUBSTRING_BOOST if (q_norm in c_norm or c_norm in q_norm) else 0.0
    return base + boost


# ── dual-facility expansion ───────────────────────────────────────────────────

def expand_dual_facility(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        port = row["Port"]
        if DUAL_FACILITY_SEPARATOR in port:
            for half in [h.strip() for h in port.split(DUAL_FACILITY_SEPARATOR)]:
                new_row = row.copy()
                new_row["Port"] = half
                new_row["original_name"] = port
                rows.append(new_row)
        else:
            row = row.copy()
            row["original_name"] = port
            rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


# ── single-name matcher ───────────────────────────────────────────────────────

def match_single(query: str, wpi_df: pd.DataFrame) -> dict:

    # 1. Confirmed no-match
    if query in CONFIRMED_NO_MATCH:
        return {"wpi_port_name": None, "wpi_idx": None, "wpi_lat": None, "wpi_lon": None,
                "match_score": None, "match_method": "confirmed_no_match", "matched": False}

    # 2. Manual override
    if query in MANUAL_OVERRIDES:
        wpi_idx, wpi_name, _ = MANUAL_OVERRIDES[query]
        if wpi_idx is not None:
            row = wpi_df.loc[wpi_idx]
        else:
            hits = wpi_df[wpi_df["Main Port Name"].str.lower() == wpi_name.lower()]
            if hits.empty:
                return {"wpi_port_name": None, "wpi_idx": None, "wpi_lat": None,
                        "wpi_lon": None, "match_score": None,
                        "match_method": "override_lookup_failed", "matched": False}
            row = hits.iloc[0]
            wpi_idx = row.name
        return {"wpi_port_name": row["Main Port Name"], "wpi_idx": int(wpi_idx),
                "wpi_lat": row["Latitude"], "wpi_lon": row["Longitude"],
                "match_score": 100.0, "match_method": "manual_override", "matched": True}

    # 3. Fuzzy match
    wpi_names = wpi_df["Main Port Name"].tolist()
    scores = [(name, score_pair(query, name)) for name in wpi_names]
    scores.sort(key=lambda x: x[1], reverse=True)
    best_name, best_score = scores[0]

    if best_score >= AUTO_ACCEPT_THRESHOLD:
        hits = wpi_df[wpi_df["Main Port Name"] == best_name]
        row = hits.iloc[0]
        return {"wpi_port_name": row["Main Port Name"], "wpi_idx": int(row.name),
                "wpi_lat": row["Latitude"], "wpi_lon": row["Longitude"],
                "match_score": best_score, "match_method": "fuzzy_auto", "matched": True}

    return {"wpi_port_name": None, "wpi_idx": None, "wpi_lat": None, "wpi_lon": None,
            "match_score": best_score, "match_method": "below_threshold",
            "matched": False, "top5": scores[:5]}


# ── main pipeline ─────────────────────────────────────────────────────────────

def run_container_matching():
    container_df = pd.read_csv(CONTAINER_CSV)
    wpi_df = pd.read_csv(WPI_CSV, encoding="utf-8-sig", low_memory=False)
    print(f"Container ports: {len(container_df)} | WPI: {len(wpi_df)}")

    # TEU extraction with walk-back
    container_df[["TEU_value", "TEU_year"]] = container_df.apply(
        lambda r: pd.Series(extract_teu(r)), axis=1
    )
    container_df["log1p_TEU"] = np.log1p(container_df["TEU_value"].fillna(0))
    top_teu = container_df["TEU_value"].dropna().nlargest(MEGA_HUB_N)
    container_df["is_mega_hub"] = container_df["TEU_value"].isin(top_teu.values)

    # Dual-facility expansion
    expanded = expand_dual_facility(container_df)
    print(f"After dual-facility expansion: {len(expanded)} rows")

    # Match all ports
    results = []
    unreviewed = []

    for _, row in expanded.iterrows():
        query = row["Port"]
        result = match_single(query, wpi_df)

        if result.get("top5"):
            unreviewed.append({"query": query, "score": result["match_score"],
                               "top5": result.pop("top5")})

        result.update({
            "query_name": query,
            "original_name": row["original_name"],
            "TEU_value": row["TEU_value"],
            "TEU_year": row["TEU_year"],
            "log1p_TEU": row["log1p_TEU"],
            "is_mega_hub": row["is_mega_hub"],
        })
        results.append(result)

    # Summary
    matched_n = sum(r["matched"] for r in results)
    no_match_n = sum(r["match_method"] == "confirmed_no_match" for r in results)
    below_n = len(unreviewed)
    print(f"\nMatch summary: {matched_n}/{len(results)} matched")
    print(f"  confirmed_no_match: {no_match_n}")
    print(f"  below_threshold (needs review): {below_n}")

    if unreviewed:
        print("\n--- NEEDS MANUAL REVIEW ---")
        for item in unreviewed:
            print(f"\n  {item['query']}  (best: {item['score']:.1f})")
            for name, sc in item["top5"]:
                print(f"    {sc:.1f}  {name}")

    # Save
    output_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "top5"} for r in results]
    )
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    output_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved: {OUTPUT_CSV}")

    cols = ["query_name", "wpi_port_name", "wpi_idx", "match_score",
            "match_method", "TEU_value", "TEU_year", "is_mega_hub"]
    print(output_df[cols].to_string())
    return output_df


if __name__ == "__main__":
    df = run_container_matching()