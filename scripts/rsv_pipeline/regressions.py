"""Exact lag-specific single-exposure grouped-binomial logistic GLM (Newey-West HAC lag 4 + BH FDR), coverage tiers, PMMoV QC, and ma3 peak sensitivity."""
import numpy as np
import pandas as pd
from scipy import stats


def _fit_grouped_binomial_hac(y, n, X, maxlags=4):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = n * p * (1.0 - p)
        g = X.T @ (y - n * p)
        H = X.T @ (X * w[:, None])
        step = np.linalg.solve(H + 1e-12 * np.eye(X.shape[1]), g)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = n * p * (1.0 - p)
    H_inv = np.linalg.inv(X.T @ (X * w[:, None]))
    U = X * (y - n * p)[:, None]
    S = U.T @ U
    # Note: Newey-West HAC autocorrelation lags index consecutive rows of the 153 non-zero testing weeks (omitting 1 zero-testing 2023 week: 2023-W12).
    for lag in range(1, maxlags + 1):
        wt = 1.0 - lag / (maxlags + 1.0)
        gamma = U[lag:].T @ U[:-lag]
        S += wt * (gamma + gamma.T)
    cov = H_inv @ S @ H_inv
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pval = 2.0 * stats.norm.sf(np.abs(z))
    return beta, se, pval


def _bh_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.clip(np.minimum.accumulate(q[::-1])[::-1], 0.0, 1.0)
    out = np.empty(m)
    out[order] = q
    return out


def run_table4a_distributed_lag_glm(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce Table 4A same-week and -4 to +4 week lag-specific single-exposure grouped-binomial associations."""
    all_rows = []
    for col_ww, label in (("detected_10x_rpm", "10x_NTC_RPM"), ("detected_100x_rpm", "100x_NTC_RPM")):
        tmp_rows = []
        for lag in range(-4, 5):
            tmp = df.copy()
            tmp["ww_lag"] = tmp[col_ww].shift(lag)
            tmp["ww_s_lag"] = tmp["ww_sampled"].shift(lag)
            sub = tmp[(tmp["ww_s_lag"] == 1) & (tmp["tested"] > 0) & tmp["ww_lag"].notna()].copy()
            X = np.column_stack([
                np.ones(len(sub)),
                sub["ww_lag"].values,
                sub["sin1"].values,
                sub["cos1"].values,
                sub["sin2"].values,
                sub["cos2"].values,
                (sub["iso_year"] == 2024).astype(float).values,
                (sub["iso_year"] == 2025).astype(float).values,
                sub["inpatient_frac"].values,
            ])
            b, se, pv = _fit_grouped_binomial_hac(sub["pos"].values, sub["tested"].values, X, maxlags=4)
            tmp_rows.append({
                "threshold": label,
                "lag_weeks": lag,
                "lag_interpretation": "Same week" if lag == 0 else (f"WW leads clinical by {lag}w" if lag > 0 else f"Clinical leads WW by {-lag}w"),
                "n_paired_weeks": len(sub),
                "aOR": round(float(np.exp(b[1])), 3),
                "CI95_lo": round(float(np.exp(b[1] - 1.96 * se[1])), 3),
                "CI95_hi": round(float(np.exp(b[1] + 1.96 * se[1])), 3),
                "raw_p": round(float(pv[1]), 5),
            })
        qvals = _bh_adjust([r["raw_p"] for r in tmp_rows])
        for r, qv in zip(tmp_rows, qvals):
            r["BH_p"] = round(float(qv), 5)
            all_rows.append(r)
    return pd.DataFrame(all_rows)


def run_peak_delineation_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate sensitivity of epidemic peak counts and peak weeks to ma3 thresholds and merge windows (both weekly counts and weekly positivity rate %)."""
    pos_s = df["pos"].values.astype(float)
    rate_pct = np.where(df["tested"].values > 0, 100.0 * pos_s / np.maximum(df["tested"].values, 1), np.nan)
    wks = df["iso_week_id"].values
    rows = []
    for metric_name, arr in (("weekly_count", pos_s), ("weekly_positivity_pct", rate_pct)):
        ma3 = pd.Series(arr).rolling(3, center=True, min_periods=1).mean().values
        for thresh in (4.0, 4.5, 5.0):
            for merge_w in (8, 12, 16):
                cands = []
                for i in range(len(ma3)):
                    lo, hi = max(0, i - 8), min(len(ma3), i + 9)
                    if not np.isnan(ma3[i]) and ma3[i] >= thresh and ma3[i] == np.nanmax(ma3[lo:hi]):
                        cands.append((i, wks[i], round(float(ma3[i]), 2)))
                merged = []
                for c in cands:
                    if merged and (c[0] - merged[-1][0]) < merge_w:
                        if c[2] > merged[-1][2]:
                            merged[-1] = c
                    else:
                        merged.append(c)
                if metric_name == "weekly_count" and thresh == 4.5 and merge_w == 12:
                    note = "Primary specification (4 waves)"
                elif len(merged) == 4:
                    note = "Identical 4 main waves"
                else:
                    note = f"{len(merged)} local peaks (includes secondary shoulder/early peak)"
                rows.append({
                    "metric": metric_name,
                    "ma3_threshold": thresh,
                    "merge_window_weeks": merge_w,
                    "n_peaks": len(merged),
                    "peak_weeks": "; ".join(f"{x[1]} (ma3={x[2]:.2f})" for x in merged),
                    "notes": note,
                })
    return pd.DataFrame(rows)


def run_table4a_tiered_coverage_glm(df: pd.DataFrame) -> pd.DataFrame:
    """Post-hoc exploratory Table 4A stratification combining existing 10x NTC RPM and >=20% F/G 10x coverage cutoffs.

    Tier 0: <10x NTC RPM (not detected)
    Tier 1: >=10x NTC RPM and <20% F/G 10x coverage (low-coverage / single-amplicon)
    Tier 2: >=10x NTC RPM and >=20% F/G 10x coverage (multi-amplicon / lineage-reportable; exact 28 qualified weeks)
    Uses identical grouped-binomial GLM + Newey-West HAC (lag 4) covariates as primary Table 4A.
    """
    rows = []
    for lag in (0, 1):
        tmp = df.copy()
        tmp["tier_lag"] = tmp["ww_tier"].shift(lag)
        tmp["ww_s_lag"] = tmp["ww_sampled"].shift(lag)
        sub = tmp[(tmp["ww_s_lag"] == 1) & (tmp["tested"] > 0) & tmp["tier_lag"].notna()].copy()
        base = np.column_stack([
            sub["sin1"].values,
            sub["cos1"].values,
            sub["sin2"].values,
            sub["cos2"].values,
            (sub["iso_year"] == 2024).astype(float).values,
            (sub["iso_year"] == 2025).astype(float).values,
            sub["inpatient_frac"].values,
        ])
        X_cat = np.column_stack([
            np.ones(len(sub)),
            (sub["tier_lag"] == 1).astype(float).values,
            (sub["tier_lag"] == 2).astype(float).values,
            base,
        ])
        b_cat, se_cat, p_cat = _fit_grouped_binomial_hac(sub["pos"].values, sub["tested"].values, X_cat, maxlags=4)

        X_tr = np.column_stack([np.ones(len(sub)), sub["tier_lag"].values.astype(float), base])
        b_tr, se_tr, p_tr = _fit_grouped_binomial_hac(sub["pos"].values, sub["tested"].values, X_tr, maxlags=4)

        lag_lbl = "Same week" if lag == 0 else "WW leads clinical by 1w"
        for t_idx, t_name in ((0, "Tier_0_below_10x_NTC"), (1, "Tier_1_10x_NTC_cov_lt_20pct"), (2, "Tier_2_10x_NTC_cov_ge_20pct")):
            g = sub[sub["tier_lag"] == t_idx]
            mean_pos = round(float(g["pos"].mean()), 2) if len(g) else np.nan
            mean_rate_pct = round(float(g["pos_rate"].mean() * 100.0), 2) if len(g) else np.nan
            ge10_n = int((g["pos_rate"] >= 0.10).sum())
            ge10_pct = round(float((g["pos_rate"] >= 0.10).mean() * 100.0), 1) if len(g) else np.nan
            if t_idx == 0:
                aor, lo, hi, pv = 1.0, np.nan, np.nan, np.nan
            else:
                aor = round(float(np.exp(b_cat[t_idx])), 3)
                lo = round(float(np.exp(b_cat[t_idx] - 1.96 * se_cat[t_idx])), 3)
                hi = round(float(np.exp(b_cat[t_idx] + 1.96 * se_cat[t_idx])), 3)
                pv = round(float(p_cat[t_idx]), 5)
            rows.append({
                "lag_weeks": lag,
                "lag_interpretation": lag_lbl,
                "term": t_name,
                "n_weeks": int(len(g)),
                "mean_clinical_pos": mean_pos,
                "mean_clinical_pos_rate_pct": mean_rate_pct,
                "high_activity_ge10pct_n": ge10_n,
                "high_activity_ge10pct_pct": ge10_pct,
                "aOR": aor,
                "CI95_lo": lo,
                "CI95_hi": hi,
                "p_value": pv,
            })
        rows.append({
            "lag_weeks": lag,
            "lag_interpretation": lag_lbl,
            "term": "Ordinal_trend_per_tier_0_1_2",
            "n_weeks": int(len(sub)),
            "mean_clinical_pos": round(float(sub["pos"].mean()), 2),
            "mean_clinical_pos_rate_pct": round(float(sub["pos_rate"].mean() * 100.0), 2),
            "high_activity_ge10pct_n": int((sub["pos_rate"] >= 0.10).sum()),
            "high_activity_ge10pct_pct": round(float((sub["pos_rate"] >= 0.10).mean() * 100.0), 1),
            "aOR": round(float(np.exp(b_tr[1])), 3),
            "CI95_lo": round(float(np.exp(b_tr[1] - 1.96 * se_tr[1])), 3),
            "CI95_hi": round(float(np.exp(b_tr[1] + 1.96 * se_tr[1])), 3),
            "p_value": round(float(p_tr[1]), 5),
        })

    # Dominant-subtype coverage sensitivity (requires the higher-RPM subtype itself to reach >=20% F/G 10x coverage; reclassifies 2024-W10 from Tier 2 to Tier 1)
    tmp_dom = df.copy()
    dom_cov = np.where(tmp_dom["rpm_A"] >= tmp_dom["rpm_B"], tmp_dom["cov_10x_A"], tmp_dom["cov_10x_B"])
    tmp_dom["tier_dom"] = np.where(
        (tmp_dom["detected_10x_rpm"] == 1) & (dom_cov >= 0.20), 2,
        np.where(tmp_dom["detected_10x_rpm"] == 1, 1, 0),
    )
    sub = tmp_dom[(tmp_dom["ww_sampled"] == 1) & (tmp_dom["tested"] > 0)].copy()
    base = np.column_stack([
        sub["sin1"].values, sub["cos1"].values, sub["sin2"].values, sub["cos2"].values,
        (sub["iso_year"] == 2024).astype(float).values, (sub["iso_year"] == 2025).astype(float).values,
        sub["inpatient_frac"].values,
    ])
    X_cat = np.column_stack([np.ones(len(sub)), (sub["tier_dom"] == 1).astype(float).values, (sub["tier_dom"] == 2).astype(float).values, base])
    b_c, se_c, p_c = _fit_grouped_binomial_hac(sub["pos"].values, sub["tested"].values, X_cat, maxlags=4)
    X_tr = np.column_stack([np.ones(len(sub)), sub["tier_dom"].values.astype(float), base])
    b_t, se_t, p_t = _fit_grouped_binomial_hac(sub["pos"].values, sub["tested"].values, X_tr, maxlags=4)
    for t_idx, t_name in ((1, "Sensitivity_DominantSubtype_Tier_1"), (2, "Sensitivity_DominantSubtype_Tier_2")):
        g = sub[sub["tier_dom"] == t_idx]
        rows.append({
            "lag_weeks": 0, "lag_interpretation": "Same week (dominant-subtype cov sensitivity)", "term": t_name,
            "n_weeks": int(len(g)), "mean_clinical_pos": round(float(g["pos"].mean()), 2),
            "mean_clinical_pos_rate_pct": round(float(g["pos_rate"].mean() * 100.0), 2),
            "high_activity_ge10pct_n": int((g["pos_rate"] >= 0.10).sum()),
            "high_activity_ge10pct_pct": round(float((g["pos_rate"] >= 0.10).mean() * 100.0), 1),
            "aOR": round(float(np.exp(b_c[t_idx])), 3),
            "CI95_lo": round(float(np.exp(b_c[t_idx] - 1.96 * se_c[t_idx])), 3),
            "CI95_hi": round(float(np.exp(b_c[t_idx] + 1.96 * se_c[t_idx])), 3),
            "p_value": round(float(p_c[t_idx]), 5),
        })
    rows.append({
        "lag_weeks": 0, "lag_interpretation": "Same week (dominant-subtype cov sensitivity)", "term": "Sensitivity_DominantSubtype_Ordinal_trend",
        "n_weeks": int(len(sub)), "mean_clinical_pos": round(float(sub["pos"].mean()), 2),
        "mean_clinical_pos_rate_pct": round(float(sub["pos_rate"].mean() * 100.0), 2),
        "high_activity_ge10pct_n": int((sub["pos_rate"] >= 0.10).sum()),
        "high_activity_ge10pct_pct": round(float((sub["pos_rate"] >= 0.10).mean() * 100.0), 1),
        "aOR": round(float(np.exp(b_t[1])), 3),
        "CI95_lo": round(float(np.exp(b_t[1] - 1.96 * se_t[1])), 3),
        "CI95_hi": round(float(np.exp(b_t[1] + 1.96 * se_t[1])), 3),
        "p_value": round(float(p_t[1]), 5),
    })
    return pd.DataFrame(rows)


def run_pmmov_qc_and_freyja_summary(df: pd.DataFrame, data_dir) -> pd.DataFrame:
    """Summarize 154-week PMMoV fecal-RNA QC and terminal-collapsed Freyja wastewater-clinical lineage concordance."""
    from pathlib import Path
    qc = pd.read_csv(Path(data_dir) / "wastewater" / "wastewater_pmmov_qc_154w.csv")
    fr = pd.read_csv(Path(data_dir) / "wastewater" / "wastewater_freyja_lineage_comparison.tsv", sep="\t")

    fr_ev = fr[fr["clinical_window_n"].fillna(0) > 0].copy()

    def _wk_boot_ci(sub_df, col, B=5000, seed=42):
        rng = np.random.default_rng(seed)
        wks = sorted(sub_df["iso_week_id"].unique())
        gn = np.array([len(sub_df[sub_df["iso_week_id"] == w]) for w in wks], dtype=float)
        gk = np.array([sub_df.loc[sub_df["iso_week_id"] == w, col].sum() for w in wks], dtype=float)
        idx = rng.integers(0, len(wks), size=(B, len(wks)))
        rates = gk[idx].sum(axis=1) / gn[idx].sum(axis=1) * 100.0
        lo, hi = np.percentile(rates, [2.5, 97.5])
        return int(sub_df[col].sum()), len(sub_df), float(sub_df[col].mean() * 100.0), float(lo), float(hi)

    all_d_k, all_d_n, all_d_p, all_d_lo, all_d_hi = _wk_boot_ci(fr_ev, "dominant_compatible_with_window_dominant")
    all_a_k, all_a_n, all_a_p, all_a_lo, all_a_hi = _wk_boot_ci(fr_ev, "dominant_compatible_with_any_window_clade")
    res_med = float(fr_ev["freyja_residual"].median())
    res_q25, res_q75 = [float(x) for x in np.percentile(fr_ev["freyja_residual"].dropna(), [25, 75])]
    res_min, res_max = float(fr_ev["freyja_residual"].min()), float(fr_ev["freyja_residual"].max())

    pm_pos = int((qc["pmmov_call"] == "Positive").sum())
    pm_ct = pd.to_numeric(qc["pmmov_ct"], errors="coerce").dropna()

    return pd.DataFrame([
        {
            "metric": "PMMoV_extraction_QC_154w",
            "value": f"Positive={pm_pos}/154 ({100.0*pm_pos/len(qc):.1f}%); Median Ct={pm_ct.median():.2f} (IQR {np.percentile(pm_ct,25):.2f}-{np.percentile(pm_ct,75):.2f})",
            "detail": f"Range={pm_ct.min():.2f}-{pm_ct.max():.2f}; standard curve y=-3.25x+48.2, R2=0.998, efficiency=103%",
        },
        {
            "metric": "Freyja_lineage_concordance_all_36_subtype_weeks_collapsed",
            "value": f"Dominant={all_d_k}/{all_d_n} ({all_d_p:.1f}%, 95% CI {all_d_lo:.1f}%-{all_d_hi:.1f}%)",
            "detail": f"Any compatible={all_a_k}/{all_a_n} ({all_a_p:.1f}%, 95% CI {all_a_lo:.1f}%-{all_a_hi:.1f}%) across {fr_ev['iso_week_id'].nunique()} distinct weeks; Freyja residual median={res_med:.2f} (IQR {res_q25:.2f}-{res_q75:.2f}, range {res_min:.2f}-{res_max:.2f}); 2025-W49/RSVa collapsed to terminal A.D.2.2",
        },
    ])


def run_table4_wastewater_robustness_sensitivity(df: pd.DataFrame, data_dir) -> pd.DataFrame:
    """Comprehensive robustness sensitivity checks for Table 4 wastewater-clinical association:
    1. Leave-top-10 highest RPM weeks;
    2. Year-stratified crude OR & adjusted GLM (2023, 2024, 2025) + year x exposure interaction;
    3. Tuesday-sampling alignment sensitivity (2-week union t or t-1);
    4. HAC bandwidth sensitivity (maxlags = 2, 4, 6);
    
    """
    from pathlib import Path
    rows = []

    def _fit_spec(sub_df, exp_col, include_year=True, maxlags=4):
        cols = [np.ones(len(sub_df)), sub_df[exp_col].values.astype(float),
                sub_df["sin1"].values, sub_df["cos1"].values, sub_df["sin2"].values, sub_df["cos2"].values]
        if include_year:
            cols.extend([(sub_df["iso_year"] == 2024).astype(float).values, (sub_df["iso_year"] == 2025).astype(float).values])
        cols.extend([sub_df["inpatient_frac"].values])
        X = np.column_stack(cols)
        b, se, pv = _fit_grouped_binomial_hac(sub_df["pos"].values, sub_df["tested"].values, X, maxlags=maxlags)
        return round(float(np.exp(b[1])), 3), round(float(np.exp(b[1] - 1.96 * se[1])), 3), round(float(np.exp(b[1] + 1.96 * se[1])), 3), round(float(pv[1]), 5)

    paired = df[(df["ww_sampled"] == 1) & (df["tested"] > 0)].copy()

    # 1. Leave-top-10 highest rpm_total weeks
    top10_ids = set(paired.sort_values(["rpm_total", "iso_week_id"], ascending=[False, True]).head(10)["iso_week_id"])
    no_top10 = paired[~paired["iso_week_id"].isin(top10_ids)].copy()
    for col, lbl in (("detected_10x_rpm", "10xNTC_leave_top10_RPM"), ("detected_100x_rpm", "100xNTC_leave_top10_RPM")):
        aor, lo, hi, pv = _fit_spec(no_top10, col, include_year=True, maxlags=4)
        rows.append({"category": "Influence_leave_top10_RPM", "specification": lbl, "n_weeks": len(no_top10), "aOR_or_metric": aor, "CI95_lo": lo, "CI95_hi": hi, "p_value": pv, "note": "Excludes 10 highest rpm_total paired weeks"})

    # 2. Year-stratified full harmonic-adjusted GLM AND non-harmonic (inpatient-fraction only) GLM
    for yr in (2023, 2024, 2025):
        sy = paired[paired["iso_year"] == yr].copy()
        p1 = sy[sy["detected_10x_rpm"] == 1]
        p0 = sy[sy["detected_10x_rpm"] == 0]
        a, b = int(p1["pos"].sum()), int(p1["tested"].sum() - p1["pos"].sum())
        c, d = int(p0["pos"].sum()), int(p0["tested"].sum() - p0["pos"].sum())
        crude = round((a * d) / (b * c), 3) if b * c > 0 else np.nan
        aor, lo, hi, pv = _fit_spec(sy, "detected_10x_rpm", include_year=False, maxlags=4)
        rows.append({"category": "Year_stratified_10xNTC_full_harmonics", "specification": f"Year_{yr}_adjusted_GLM", "n_weeks": len(sy), "aOR_or_metric": aor, "CI95_lo": lo, "CI95_hi": hi, "p_value": pv, "note": f"Full 4-harmonic+inpatient-fraction GLM; Crude OR={crude:.2f}; WW+={len(p1)}/{len(sy)} ({100*len(p1)/len(sy):.1f}%)"})
        X_nh = np.column_stack([np.ones(len(sy)), sy["detected_10x_rpm"].values.astype(float), sy["inpatient_frac"].values])
        bn, sen, pvn = _fit_grouped_binomial_hac(sy["pos"].values, sy["tested"].values, X_nh, maxlags=4)
        rows.append({"category": "Year_stratified_10xNTC_no_harmonics", "specification": f"Year_{yr}_adjusted_no_harmonics", "n_weeks": len(sy),
                     "aOR_or_metric": round(float(np.exp(bn[1])), 3),
                     "CI95_lo": round(float(np.exp(bn[1] - 1.96 * sen[1])), 3),
                     "CI95_hi": round(float(np.exp(bn[1] + 1.96 * sen[1])), 3),
                     "p_value": round(float(pvn[1]), 5),
                     "note": f"inpatient-fraction only (omitting 4 Fourier harmonics that absorb single-year wave); Crude OR={crude:.2f}"})

    # Year x exposure interaction (reference 2023)
    exp = paired["detected_10x_rpm"].values.astype(float)
    y24 = (paired["iso_year"] == 2024).astype(float).values
    y25 = (paired["iso_year"] == 2025).astype(float).values
    X_int = np.column_stack([
        np.ones(len(paired)), exp, exp * y24, exp * y25,
        paired["sin1"].values, paired["cos1"].values, paired["sin2"].values, paired["cos2"].values,
        y24, y25, paired["inpatient_frac"].values,
    ])
    bi, sei, pvi = _fit_grouped_binomial_hac(paired["pos"].values, paired["tested"].values, X_int, maxlags=4)
    for idx_t, lbl in ((2, "Interaction_10xNTC_x_2024_vs_2023"), (3, "Interaction_10xNTC_x_2025_vs_2023")):
        rows.append({"category": "Year_x_exposure_interaction", "specification": lbl, "n_weeks": len(paired),
                     "aOR_or_metric": round(float(np.exp(bi[idx_t])), 3),
                     "CI95_lo": round(float(np.exp(bi[idx_t] - 1.96 * sei[idx_t])), 3),
                     "CI95_hi": round(float(np.exp(bi[idx_t] + 1.96 * sei[idx_t])), 3),
                     "p_value": round(float(pvi[idx_t]), 5), "note": "Ratio of ORs relative to 2023 baseline"})

    # 3. Tuesday-sampling alignment sensitivity (2-week union t or t-1)
    tmp = df.copy()
    tmp["ww_union_0_1"] = ((tmp["detected_10x_rpm"].fillna(0) == 1) | (tmp["detected_10x_rpm"].shift(1).fillna(0) == 1)).astype(int)
    tmp["ww_s_union"] = ((tmp["ww_sampled"] == 1) & (tmp["ww_sampled"].shift(1) == 1)).astype(int)
    sub_u = tmp[(tmp["ww_s_union"] == 1) & (tmp["tested"] > 0)].copy()
    aor_u, lo_u, hi_u, pv_u = _fit_spec(sub_u, "ww_union_0_1", include_year=True, maxlags=4)
    rows.append({"category": "Tuesday_alignment_sensitivity", "specification": "10xNTC_2week_union_t_or_tminus1", "n_weeks": len(sub_u), "aOR_or_metric": aor_u, "CI95_lo": lo_u, "CI95_hi": hi_u, "p_value": pv_u, "note": "Any 10xNTC signal in week t or t-1 bracketing Tuesday sampling vs Mon-Sun ISO week"})

    # 4. HAC bandwidth sensitivity (maxlags = 2, 4, 6)
    for ml in (2, 4, 6):
        aor_h, lo_h, hi_h, pv_h = _fit_spec(paired, "detected_10x_rpm", include_year=True, maxlags=ml)
        rows.append({"category": "HAC_bandwidth_sensitivity", "specification": f"10xNTC_lag0_HAC_maxlags_{ml}", "n_weeks": len(paired), "aOR_or_metric": aor_h, "CI95_lo": lo_h, "CI95_hi": hi_h, "p_value": pv_h, "note": f"Newey-West HAC bandwidth = {ml} weeks"})

    return pd.DataFrame(rows)



def run_wastewater_phase_coverage_summary(df: pd.DataFrame, pkg_root) -> pd.DataFrame:
    """Summarize combined F+G >=10x coding coverage across epidemic phases and Spearman correlation with clinical positivity."""
    from pathlib import Path
    fg78 = pd.read_csv(Path(pkg_root) / "results" / "wastewater" / "fg_combined_coverage_78tracks_2023_2025.tsv", sep="\t")
    m = fg78.merge(df[["iso_week_id", "pos", "tested", "pos_rate", "cov_10x_A", "cov_10x_B"]], on="iso_week_id", how="left")
    wk_to_idx = {w: i for i, w in enumerate(df["iso_week_id"])}
    peaks = [wk_to_idx[w] for w in ("2023-W33", "2024-W10", "2024-W52", "2025-W40")]

    def _phase(wk):
        i = wk_to_idx[wk]
        d = min((i - p for p in peaks), key=lambda x: abs(x))
        if -8 <= d <= -3:
            return "Early_rising_-8_to_-3w"
        if -2 <= d <= 2:
            return "Peak_core_-2_to_+2w"
        if 3 <= d <= 8:
            return "Post_peak_+3_to_+8w"
        return "Inter_epidemic_gt8w"

    m["epidemic_phase"] = m["iso_week_id"].map(_phase)
    valid = m.dropna(subset=["pos_rate", "fg_combined_coverage_10x_percent"])
    rho, pval = stats.spearmanr(valid["pos_rate"], valid["fg_combined_coverage_10x_percent"])

    rows = []
    order = ["Early_rising_-8_to_-3w", "Peak_core_-2_to_+2w", "Post_peak_+3_to_+8w", "Inter_epidemic_gt8w"]
    for ph in order:
        g = m[m["epidemic_phase"] == ph]
        c = g["fg_combined_coverage_10x_percent"]
        rows.append({
            "epidemic_phase": ph,
            "n_tracks": int(len(g)),
            "median_fg_cov_10x_pct": round(float(c.median()), 2),
            "iqr_lo_pct": round(float(c.quantile(0.25)), 2),
            "iqr_hi_pct": round(float(c.quantile(0.75)), 2),
            "ge20_n": int((c >= 20.0).sum()),
            "ge20_pct": round(float((c >= 20.0).mean() * 100.0), 1),
            "mean_clin_pos_rate_pct": round(float(g["pos_rate"].mean() * 100.0), 2),
            "spearman_rho_all78": round(float(rho), 3),
            "spearman_p_all78": round(float(pval), 4),
        })
    return pd.DataFrame(rows)
