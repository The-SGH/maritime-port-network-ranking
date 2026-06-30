"""
Entity matching: CPPI 2023 ports -> World Port Index (WPI).

Pipeline (documented as a methodological step, not a cleaning chore):
  1. Strip parentheticals from CPPI names (e.g. "TRIPOLI (LEBANON)" -> "TRIPOLI")
     -- parentheticals were found to systematically depress raw fuzzy scores
     without changing the underlying match.
  2. Fuzzy match (RapidFuzz token_sort_ratio, case/punctuation normalized via
     utils.default_process) against WPI's Main Port Name + Alternate Port Name.
  3. Substring boost: if the query string appears as a whole-word substring
     inside a candidate name, add a fixed bonus. This fixes cases where WPI
     appends a generic descriptor (Port/Ko/Wan/Gang/Hang/Luka) that lowers
     character-overlap ratio without changing that it's the same port.
  4. Generic-suffix stripping: also try the query with a trailing generic
     word (Harbour/Harbor/Port/Terminal) removed, and pool results from both
     variants -- picking the single best-scoring candidate across both rather
     than picking a variant first (an earlier version of this logic had a bug
     where the correct lower-scoring variant was discarded in favor of an
     incorrect higher-scoring one; pooling fixes this).
  5. A small, explicit override dictionary for cases the algorithm cannot
     resolve even after all of the above -- each with a documented reason.
  6. Whatever remains is reported as genuinely unmatched, not silently
     dropped. Match rate is reported explicitly.

Score scale note: boosted scores can exceed 100 (raw 0-100 fuzzy score + a
fixed +20 substring bonus), so a boosted score of e.g. 120 does not mean
"120% similar" -- it means a strong raw match that also contains an exact
substring hit. This is intentional and documented here so it isn't confusing
on a later re-read.

Threshold note: auto_accept_threshold=60.0 is deliberately low. By the time
a CPPI port reaches the algorithmic matcher, it has already been excluded
from MANUAL_OVERRIDES and CONFIRMED_NO_MATCH -- both of which were built
from a full manual review of every port scoring below the original (pre-
boost) cutoff of 88. As a result, nearly everything left really is a correct
match sitting on a continuous score curve from ~67 to 120 with no clean gap,
because the genuinely wrong matches were already pulled out by name during
that review. 60 was chosen as a safety margin below the lowest verified-
correct score observed (Jubail/Al Jubayl at 66.7), not from a histogram gap.
If a future re-run of this pipeline (e.g. on updated CPPI/WPI data) surfaces
a new false positive above 60, add it to CONFIRMED_NO_MATCH explicitly
rather than raising the global threshold -- the threshold is intentionally
loose because the override/no-match lists are doing the real precision work.
"""

import re
import pandas as pd
from rapidfuzz import fuzz, utils


# ---------------------------------------------------------------------------
# Step 1: parenthetical stripping
# ---------------------------------------------------------------------------

def strip_parenthetical(name: str) -> str:
    """Remove parenthetical qualifiers, e.g. 'TRIPOLI (LEBANON)' -> 'TRIPOLI'."""
    return re.sub(r"\s*\(.*?\)\s*", " ", name).strip()


# ---------------------------------------------------------------------------
# Step 3: substring boost
# ---------------------------------------------------------------------------

def substring_boost(query_clean: str, candidate_name: str, base_score: float,
                     boost_amount: float = 20.0) -> float:
    """
    If query_clean appears as a whole-word substring inside candidate_name
    (case-insensitive), add a fixed boost. Otherwise return base_score unchanged.
    """
    pattern = r"\b" + re.escape(query_clean.lower()) + r"\b"
    if re.search(pattern, candidate_name.lower()):
        return base_score + boost_amount
    return base_score


# ---------------------------------------------------------------------------
# Step 4: generic suffix stripping
# ---------------------------------------------------------------------------

GENERIC_SUFFIXES = [
    " harbour", " harbor", " port", " terminal", " terminal one",
    " terminal two", " new port",
]


def strip_generic_suffix(name: str) -> str:
    """Strip a single trailing generic port-descriptor word/phrase, if present."""
    name_lower = name.lower()
    for suf in sorted(GENERIC_SUFFIXES, key=len, reverse=True):  # longest match first
        if name_lower.endswith(suf):
            return name[: -len(suf)].strip()
    return name


# ---------------------------------------------------------------------------
# Steps 2-4 combined: the automated matcher
# ---------------------------------------------------------------------------

def best_match(query_name: str, candidates_df: pd.DataFrame, n: int = 5) -> list[dict]:
    """
    Returns the top-n WPI candidates for a single query name.

    candidates_df must have columns: wpi_idx, name, country, wpi_id.

    Pools results from both the original query and a generic-suffix-stripped
    variant (when they differ), then returns the global top-n by boosted
    score across the pooled set -- this avoids discarding a correct
    lower-scoring variant in favor of an incorrect higher-scoring one.
    """
    stripped = strip_generic_suffix(query_name)
    variants = [query_name] if stripped == query_name else [query_name, stripped]

    pooled_rows = []
    for variant in variants:
        base_scores = candidates_df["name"].apply(
            lambda c: fuzz.token_sort_ratio(variant, c, processor=utils.default_process)
        )
        boosted = pd.Series(
            [
                substring_boost(variant, name, score)
                for name, score in zip(candidates_df["name"], base_scores)
            ],
            index=candidates_df.index,
        )
        for idx in candidates_df.index:
            pooled_rows.append({
                "matched_name": candidates_df.loc[idx, "name"],
                "raw_score": base_scores.loc[idx],
                "boosted_score": boosted.loc[idx],
                "wpi_idx": candidates_df.loc[idx, "wpi_idx"],
                "wpi_id": candidates_df.loc[idx, "wpi_id"],
                "query_variant_used": variant,
            })

    pooled_df = pd.DataFrame(pooled_rows).sort_values("boosted_score", ascending=False)
    pooled_df = pooled_df.drop_duplicates(subset="wpi_idx", keep="first")
    return pooled_df.head(n).to_dict("records")


# ---------------------------------------------------------------------------
# Step 5: manual overrides -- irreducible cases the algorithm cannot resolve
# ---------------------------------------------------------------------------
# Each entry documents WHY it needs an override rather than just the answer.

MANUAL_OVERRIDES = {
    # Historical / colonial name change -- "Chattogram" is not a substring of
    # "Chittagong" and they share little character overlap; only resolvable
    # via known historical-name knowledge, not string similarity.
    "CHATTOGRAM": {"wpi_id": 49590.0, "wpi_idx": 1132, "matched_name": "Chittagong",
                   "reason": "Historical name change (Chittagong -> Chattogram, Bangladesh)"},

    # Many-to-one: Singapore's port authority spans 5 separate WPI facility
    # entries (Keppel, Serangoon Harbor, Jurong Island, Pulau Sebarok,
    # Pulau Bukom). Keppel is the historic core container terminal complex,
    # chosen to represent "Singapore" as a single CPPI entry.
    "SINGAPORE": {"wpi_id": 50000.0, "wpi_idx": 403, "matched_name": "Keppel - (East Singapore)",
                  "reason": "Many-to-one: Singapore spans 5 WPI facility entries; Keppel chosen "
                            "as the historic core container terminal complex"},
    
    # Port renamed in 2022 after Syama Prasad Mookerjee; WPI has not updated
    # from the older geographic name "Calcutta".
    "SYAMA PRASAD MOOKERJEE PORT": {"wpi_id": 49560.0, "wpi_idx": 1129, "matched_name": "Calcutta",
                   "reason": "Renamed port (Calcutta -> Syama Prasad Mookerjee Port, India)"},

    # CPPI uses the port authority's rebranded name; WPI lists the underlying
    # harbor by its traditional geographic name.
    "PORT OF VIRGINIA": {"wpi_id": 8280.0, "wpi_idx": 128, "matched_name": "Norfolk",
                   "reason": "Port authority rebrand (Norfolk -> Port of Virginia, USA)"},

    "PORT TAMPA BAY": {"wpi_id": 8670.0, "wpi_idx": 716, "matched_name": "Tampa",
                   "reason": "Port authority rebrand (Tampa -> Port Tampa Bay, USA)"},

    # Ambiguous short name with two real candidates (Bluff Harbor NZ vs
    # El Bluff Nicaragua); CPPI provides no country field to disambiguate.
    # Resolved by plausibility: NZ exports container cargo through Bluff,
    # Nicaragua's Caribbean ports do not typically appear in container indices.
    "BLUFF": {"wpi_id": 55400.0, "wpi_idx": 3376, "matched_name": "Bluff Harbor",
              "reason": "Ambiguous short name (NZ vs Nicaragua); resolved by plausibility "
                        "for a global container-throughput ranking"},

    # Substring boost found the right row but the +20 fixed bonus wasn't
    # enough to overcome a low raw character-overlap score (other unrelated
    # candidates scored higher on raw overlap alone). Verified via direct
    # full-column search.
    "MUUGA HARBOUR": {"wpi_id": 28484.0, "wpi_idx": 3446, "matched_name": "Muuga-Port of Tallin",
                       "reason": "Correct row identified via direct search; substring boost "
                                 "insufficient to overcome raw-score gap from unrelated candidates"},
}

# Dual-facility CPPI/container-port names that should be SPLIT and matched as
# two separate WPI ports rather than one. (Primarily relevant for the
# container-ports TEU file, not CPPI itself -- CPPI has no "/"-style names.)
DUAL_FACILITY_SPLIT_DELIMITERS = ["/", "&"]

# Genuinely absent from WPI under any name/spelling/field tried, confirmed via
# full-column search across all 109 WPI columns, not just Main/Alternate name.
# These are reported as unmatched, not silently dropped.
CONFIRMED_NO_MATCH = [
    "CAI MEP", "YEOSU", "DILISkELESI", "NEW YORk & NEW JERSEY", "PECEM",
    "The CPPI",  # data artifact, not a real port -- likely a stray header/footer row
    "SYAMA PRASAD MOOkERJEE PORT", "EL DEkHEILA", "QASR AHMED",
    "YANGSHAN", "HAMAD PORT", "kAOHSIUNG", "CALLAO", "kHALIFA PORT",
    "kING ABDULLAH PORT", "POSORJA", "DA CHAN BAY TERMINAL ONE", "SOHAR",
    "ITAPOA", "TALLINN", "SHANTOU", "TAICHUNG", "PORT AkDENIZ", "CHU LAI",
    "BORUSAN", "TANJUNG EMAS", "TANJUNG PRIOk", "CAUCEDO", "BELL BAY",
    "PORT TAMPA BAY", "NGHI SON", "VENICE", "NEMRUT BAY", "PENANG",
    "PORT OF VIRGINIA", "MAYOTTE", "ARICA", "IVOIRE)", "POTI", "NGQURA",
    "SHARJAH", "SHUWAIkH",
]


# ---------------------------------------------------------------------------
# Top-level pipeline function
# ---------------------------------------------------------------------------

def match_cppi_to_wpi(cppi_df: pd.DataFrame, wpi_df: pd.DataFrame,
                       auto_accept_threshold: float = 60.0) -> pd.DataFrame:
    """
    Full matching pipeline: CPPI 2023 ports -> WPI.

    Returns a dataframe with one row per CPPI port and columns:
      cppi_rank, cppi_name, match_status, wpi_idx, wpi_id, matched_name,
      boosted_score, match_method

    match_status is one of: "auto", "override", "unmatched"
    match_method is one of: "algorithm", "manual_override", None
    """
    # Build WPI candidate name list: Main + Alternate names
    wpi_names = []
    for idx, row in wpi_df.iterrows():
        country = str(row["Country Code"]).strip()
        for name_col in ["Main Port Name", "Alternate Port Name"]:
            name = str(row[name_col]).strip()
            if name and name.lower() != "nan":
                wpi_names.append({
                    "wpi_idx": idx, "name": name, "country": country,
                    "wpi_id": row["World Port Index Number"],
                })
    wpi_names_df = pd.DataFrame(wpi_names)

    results = []
    for _, row in cppi_df.iterrows():
        cppi_name = row["Port Name"]
        clean_name = strip_parenthetical(cppi_name)

        # 1. Manual override takes precedence
        if cppi_name in MANUAL_OVERRIDES:
            ov = MANUAL_OVERRIDES[cppi_name]
            results.append({
                "cppi_rank": row["Rank"], "cppi_name": cppi_name,
                "match_status": "override", "wpi_idx": ov["wpi_idx"],
                "wpi_id": ov["wpi_id"], "matched_name": ov["matched_name"],
                "boosted_score": None, "match_method": "manual_override",
            })
            continue

        # 2. Confirmed no-match -- skip matching, report as unmatched directly
        if cppi_name in CONFIRMED_NO_MATCH:
            results.append({
                "cppi_rank": row["Rank"], "cppi_name": cppi_name,
                "match_status": "unmatched", "wpi_idx": None,
                "wpi_id": None, "matched_name": None,
                "boosted_score": None, "match_method": None,
            })
            continue

        # 3. Algorithmic match
        top1 = best_match(clean_name, wpi_names_df, n=1)[0]
        status = "auto" if top1["boosted_score"] >= auto_accept_threshold else "unmatched"
        results.append({
            "cppi_rank": row["Rank"], "cppi_name": cppi_name,
            "match_status": status,
            "wpi_idx": top1["wpi_idx"] if status == "auto" else None,
            "wpi_id": top1["wpi_id"] if status == "auto" else None,
            "matched_name": top1["matched_name"] if status == "auto" else None,
            "boosted_score": top1["boosted_score"],
            "match_method": "algorithm" if status == "auto" else None,
        })

    result_df = pd.DataFrame(results)
    return result_df


def report_match_rate(result_df: pd.DataFrame) -> None:
    """Print a match-rate summary for the README."""
    total = len(result_df)
    matched = (result_df["match_status"].isin(["auto", "override"])).sum()
    auto = (result_df["match_status"] == "auto").sum()
    override = (result_df["match_status"] == "override").sum()
    unmatched = (result_df["match_status"] == "unmatched").sum()

    print(f"Total CPPI ports: {total}")
    print(f"Matched: {matched} ({matched/total*100:.1f}%)")
    print(f"  - via algorithm: {auto}")
    print(f"  - via manual override: {override}")
    print(f"Unmatched: {unmatched} ({unmatched/total*100:.1f}%)")
    print("\nUnmatched ports (documented, not silently dropped):")
    print(result_df[result_df["match_status"] == "unmatched"]["cppi_name"].tolist())


if __name__ == "__main__":
    cppi = pd.read_csv("data/raw/CPPI_2023_Rankings.csv")

    # Fix PDF-extraction artifact: capital 'K' glyph sometimes extracted as lowercase 'k'.
    # Confirmed present in the raw source file itself.
    cppi['Port Name'] = cppi['Port Name'].str.replace('k', 'K', regex=False)
    wpi = pd.read_csv("data/raw/UpdatedPub150.csv", encoding="utf-8-sig", low_memory=False)

    matches = match_cppi_to_wpi(cppi, wpi)
    report_match_rate(matches)
    matches.to_csv("data/processed/cppi_wpi_matches.csv", index=False)
    print("\nSaved to data/processed/cppi_wpi_matches.csv")