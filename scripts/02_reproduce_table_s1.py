#!/usr/bin/env python3
"""Reproduce Table S1 half-year denominator sensitivity checks from clinical_weekly_surveillance.csv + calendar_iso_year_bridge.csv.

Applies:
1. Uniform full-year top-5 rule: excluding the 5 highest-volume ISO weeks per ISO week-year across
   both July-December (ISO weeks 27-52 plus calendar Dec 31 bridge) and January-June (ISO weeks 1-26
   minus calendar Dec 31 bridge) strata; and
2. Symmetric within-half-year top-5 rule: excluding the 5 highest-volume ISO weeks within July-December
   and within January-June separately for each ISO week-year.
"""
import sys
try:
    import pyarrow  # noqa: F401
except Exception:
    sys.modules["pyarrow"] = None

from pathlib import Path
import pandas as pd


def compute_table_s1(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cw_path = data_dir / "clinical" / "clinical_weekly_surveillance.csv"
    if not cw_path.exists():
        cw_path = data_dir / "clinical_weekly_surveillance.csv"
    cw = pd.read_csv(cw_path)
    cw["iso_year"] = cw["iso_week_id"].str.slice(0, 4).astype(int)
    cw["iso_wk"] = cw["iso_week_id"].str.slice(6).astype(int)

    # Calendar-year boundary bridge: 2024-12-31 (36 tested, 5 RSV+) belongs to ISO week 2025-W01 (total tested=76, pos=5).
    cw["cal_tested"] = cw["tested"].astype(int)
    cw["cal_pos"] = cw["pos"].astype(int)
    cw.loc[cw["iso_week_id"] == "2025-W01", "cal_tested"] -= 36
    cw.loc[cw["iso_week_id"] == "2025-W01", "cal_pos"] -= 5

    bridge_row = pd.DataFrame([{
        "iso_week_id": "2025-W01_2024Dec31",
        "iso_year": 2024,
        "iso_wk": 53,
        "tested": int(cw.loc[cw["iso_week_id"] == "2025-W01", "tested"].iloc[0]),
        "pos": int(cw.loc[cw["iso_week_id"] == "2025-W01", "pos"].iloc[0]),
        "cal_tested": 36,
        "cal_pos": 5,
        "parent_iso_week": "2025-W01",
    }])
    cw["parent_iso_week"] = cw["iso_week_id"]
    x = pd.concat([cw[["iso_week_id", "iso_year", "iso_wk", "tested", "pos", "cal_tested", "cal_pos", "parent_iso_week"]], bridge_row], ignore_index=True)
    x["half"] = x["iso_wk"].apply(lambda w: "Jan-Jun" if w <= 26 else "Jul-Dec")
    cw["half"] = cw["iso_wk"].apply(lambda w: "Jan-Jun" if w <= 26 else "Jul-Dec")

    # 1. Uniform top-5 highest-volume ISO weeks per ISO week-year (tie-break: earliest ISO week)
    top5_by_yr = {}
    top5_yr_rows = []
    for yr in (2023, 2024, 2025):
        sub_yr = cw[cw["iso_year"] == yr].sort_values(["tested", "iso_wk"], ascending=[False, True]).head(5)
        top5_by_yr[yr] = set(sub_yr["iso_week_id"].tolist())
        for rank, (_, r) in enumerate(sub_yr.iterrows(), 1):
            top5_yr_rows.append({
                "iso_year": yr, "rank": rank, "iso_week_id": r["iso_week_id"],
                "half": r["half"], "iso_week_tested": int(r["tested"]), "iso_week_pos": int(r["pos"]),
            })

    # 2. Symmetric within-half-year top-5 highest-volume ISO weeks per ISO week-year and half-year
    top5_by_half = {}
    top5_half_rows = []
    for half in ("Jul-Dec", "Jan-Jun"):
        for yr in (2023, 2024, 2025):
            sub_h = cw[(cw["iso_year"] == yr) & (cw["half"] == half)].sort_values(["tested", "iso_wk"], ascending=[False, True]).head(5)
            top5_by_half[(yr, half)] = set(sub_h["iso_week_id"].tolist())
            for rank, (_, r) in enumerate(sub_h.iterrows(), 1):
                top5_half_rows.append({
                    "iso_year": yr, "half": half, "rank": rank, "iso_week_id": r["iso_week_id"],
                    "iso_week_tested": int(r["tested"]), "iso_week_pos": int(r["pos"]),
                })

    def fmt(df_sub):
        p, n = int(df_sub["cal_pos"].sum()), int(df_sub["cal_tested"].sum())
        return f"{p}/{n:,} ({100.0 * p / n:.2f}%)" if n > 0 else "0/0 (0.00%)", p, n

    rules = [
        ("Jul-Dec", "Primary (all July-December weeks)", lambda g, yr: g),
        ("Jul-Dec", "Weekly tested volume 55-95 cases", lambda g, yr: g[(g["tested"] >= 55) & (g["tested"] <= 95)]),
        ("Jul-Dec", "Weekly tested volume 60-85 cases", lambda g, yr: g[(g["tested"] >= 60) & (g["tested"] <= 85)]),
        ("Jul-Dec", "Excluding top 5 highest-volume ISO weeks per ISO week-year", lambda g, yr: g[~g["parent_iso_week"].isin(top5_by_yr[yr])]),
        ("Jul-Dec", "Excluding top 5 highest-volume ISO weeks within Jul-Dec (symmetric)", lambda g, yr: g[~g["parent_iso_week"].isin(top5_by_half[(yr, "Jul-Dec")])]),
        ("Jan-Jun", "January-June (all weeks)", lambda g, yr: g),
        ("Jan-Jun", "January-June (55-95 cases/week)", lambda g, yr: g[(g["tested"] >= 55) & (g["tested"] <= 95)]),
        ("Jan-Jun", "January-June (60-85 cases/week)", lambda g, yr: g[(g["tested"] >= 60) & (g["tested"] <= 85)]),
        ("Jan-Jun", "January-June (excluding top 5 highest-volume ISO weeks per ISO week-year)", lambda g, yr: g[~g["parent_iso_week"].isin(top5_by_yr[yr])]),
        ("Jan-Jun", "January-June (excluding top 5 highest-volume ISO weeks within Jan-Jun, symmetric)", lambda g, yr: g[~g["parent_iso_week"].isin(top5_by_half[(yr, "Jan-Jun")])]),
    ]

    out_rows = []
    for half, label, fn in rules:
        row = {"half_year": half, "restriction_rule": label}
        rates = {}
        for yr in (2023, 2024, 2025):
            g = x[(x["iso_year"] == yr) & (x["half"] == half)]
            s_str, p, n = fmt(fn(g, yr))
            row[f"y{yr}"] = s_str
            rates[yr] = p / n if n > 0 else 0.0
        order = sorted((2023, 2024, 2025), key=lambda y: rates[y])
        row["ordering"] = f"{order[0]} < {order[1]} < {order[2]}"
        out_rows.append(row)

    return pd.DataFrame(out_rows), pd.DataFrame(top5_yr_rows), pd.DataFrame(top5_half_rows)


def main():
    pkg_root = Path(__file__).resolve().parents[1]
    t1_df, top5_yr_df, top5_half_df = compute_table_s1(pkg_root / "data")
    out_dir = pkg_root / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    t1_df.to_csv(out_dir / "table_s1_denominator_sensitivity.csv", index=False)
    top5_yr_df.to_csv(out_dir / "table_s1_excluded_top5_year_weeks.csv", index=False)
    top5_half_df.to_csv(out_dir / "table_s1_excluded_top5_halfyear_weeks.csv", index=False)
    print("=== TABLE S1 REPRODUCED (FULL-YEAR & SYMMETRIC WITHIN-HALF-YEAR TOP-5 RULES) ===")
    print(t1_df.to_string(index=False))


if __name__ == "__main__":
    main()
