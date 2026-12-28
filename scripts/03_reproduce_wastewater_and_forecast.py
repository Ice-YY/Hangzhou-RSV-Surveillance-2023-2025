#!/usr/bin/env python3
"""One-command reproducible entrypoint for Hangzhou RSV surveillance regressions, strictly causal forecasting, and the Figure S2 preview.

Run from the repository root directory:
    python -B scripts/03_reproduce_wastewater_and_forecast.py
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import sys
try:
    import pyarrow  # noqa: F401
except Exception:
    sys.modules["pyarrow"] = None

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from rsv_pipeline.data_loader import load_unified_dataset
from rsv_pipeline.dlnm_model import run_penalized_dlnm_evaluation_and_live
from rsv_pipeline.rt_state_space import run_rt_models_and_live
from rsv_pipeline.regressions import (
    run_table4a_distributed_lag_glm,
    run_table4a_tiered_coverage_glm,
    run_peak_delineation_sensitivity,
    run_pmmov_qc_and_freyja_summary,
    run_table4_wastewater_robustness_sensitivity,
    run_wastewater_phase_coverage_summary,
)
import importlib.util
_t1_spec = importlib.util.spec_from_file_location('reproduce_table_s1', Path(__file__).resolve().parent / '02_reproduce_table_s1.py')
_t1_mod = importlib.util.module_from_spec(_t1_spec); _t1_spec.loader.exec_module(_t1_mod)
compute_table_s1 = _t1_mod.compute_table_s1
from rsv_pipeline.plotting import make_figure_s2


def newey_west_dm_test(e1: np.ndarray, e2: np.ndarray, horizon: int) -> tuple[float, float]:
    d = (e1 ** 2) - (e2 ** 2)
    n = len(d)
    d_mean = float(np.mean(d))
    d_c = d - d_mean
    max_lag = max(0, horizon - 1)
    var = float(np.dot(d_c, d_c) / n)
    for k in range(1, max_lag + 1):
        w = 1.0 - k / (max_lag + 1.0)
        var += 2.0 * w * float(np.dot(d_c[k:], d_c[:-k]) / n)
    se = float(np.sqrt(max(var, 1e-12) / n))
    stat = d_mean / se
    return stat, float(2.0 * stats.norm.sf(abs(stat)))


def circular_block_bootstrap_drmse(obs: np.ndarray, p1: np.ndarray, p2: np.ndarray, block_len: int = 4, n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(obs)
    n_blocks = int(np.ceil(n / block_len))
    obs_d = float(np.sqrt(np.mean((p1 - obs) ** 2)) - np.sqrt(np.mean((p2 - obs) ** 2)))
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_len)) % n for s in starts])[:n]
        boots[b] = np.sqrt(np.mean((p1[idx] - obs[idx]) ** 2)) - np.sqrt(np.mean((p2[idx] - obs[idx]) ** 2))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(obs_d, 3), round(float(lo), 3), round(float(hi), 3)


def build_ensembles(dlnm_preds: pd.DataFrame, rt_preds: pd.DataFrame) -> pd.DataFrame:
    """Build fixed equal-weight (50/50) strictly causal ensembles (DLNM + Damped Bayesian Rt) with heuristic averaged 95% bounds."""
    ens_rows = []
    specs = [
        ("Ensemble_50_50_Clinical", "Penalized_Poisson_DLNM_clinical", "Rt_ClinicalOnly_Median"),
        ("Ensemble_50_50_Wastewater", "Penalized_Poisson_DLNM_wastewater", "Rt_Dual_RPM_Median"),
    ]
    for ename, dmod, rmod in specs:
        for h in (1, 2, 4):
            gd = dlnm_preds[(dlnm_preds["model"] == dmod) & (dlnm_preds["horizon"] == h)].reset_index(drop=True)
            gr = rt_preds[(rt_preds["model"] == rmod) & (rt_preds["horizon"] == h)].reset_index(drop=True)
            assert (gd["iso_week_id"].values == gr["iso_week_id"].values).all()
            for i in range(len(gd)):
                ens_rows.append({
                    "model": ename,
                    "horizon": h,
                    "origin_iso_week": gd.loc[i, "origin_iso_week"],
                    "iso_week_id": gd.loc[i, "iso_week_id"],
                    "week_start": gd.loc[i, "week_start"],
                    "causal_trailing8_Nt": gd.loc[i, "causal_trailing8_Nt"],
                    "observed_Nt": int(gd.loc[i, "observed_Nt"]),
                    "observed": int(gd.loc[i, "observed"]),
                    "predicted": 0.5 * (float(gd.loc[i, "predicted"]) + float(gr.loc[i, "predicted"])),
                    "lo95": 0.5 * (float(gd.loc[i, "lo95"]) + float(gr.loc[i, "lo95"])),
                    "hi95": 0.5 * (float(gd.loc[i, "hi95"]) + float(gr.loc[i, "hi95"])),
                    "predicted_obsNt_sensitivity": 0.5 * (float(gd.loc[i, "predicted_obsNt_sensitivity"]) + float(gr.loc[i, "predicted_obsNt_sensitivity"])),
                })
    return pd.DataFrame(ens_rows)


def summarize_subset(df_preds: pd.DataFrame, subset_weeks=None, label="Waves_2_4_104w"):
    rows = []
    sub = df_preds[df_preds["iso_week_id"].isin(subset_weeks)] if subset_weeks is not None else df_preds
    for (model, h), g in sub.groupby(["model", "horizon"], sort=False):
        obs = g["observed"].values.astype(float)
        pred = g["predicted"].values.astype(float)
        po = g["predicted_obsNt_sensitivity"].values.astype(float)
        has_pi = g["lo95"].notna().all()
        if has_pi:
            lo_a = g["lo95"].values.astype(float)
            hi_a = g["hi95"].values.astype(float)
            cov = round(float(np.mean((obs >= lo_a) & (obs <= hi_a))), 3)
            pi_w = round(float(np.mean(hi_a - lo_a)), 2)
            # Proper scoring rule: 95% Interval Score (alpha = 0.05; lower is better)
            is95 = (hi_a - lo_a) + (2.0 / 0.05) * np.maximum(lo_a - obs, 0.0) + (2.0 / 0.05) * np.maximum(obs - hi_a, 0.0)
            is95_m = round(float(np.mean(is95)), 2)
        else:
            cov, pi_w, is95_m = np.nan, np.nan, np.nan
        rows.append({
            "window": label,
            "model": model,
            "horizon_weeks": int(h),
            "n_weeks": len(obs),
            "obs_total": int(obs.sum()),
            "pred_total": round(float(pred.sum()), 1),
            "RMSE": round(float(np.sqrt(np.mean((pred - obs) ** 2))), 3),
            "MAE": round(float(np.mean(np.abs(pred - obs))), 3),
            "Pearson_r": round(float(np.corrcoef(pred, obs)[0, 1]), 3),
            "Spearman_rho": round(float(stats.spearmanr(pred, obs).statistic), 3),
            "PI95_coverage": cov,
            "PI95_mean_width": pi_w,
            "IS95_proper_score": is95_m,
            "RMSE_obsNt_sensitivity": round(float(np.sqrt(np.mean((po - obs) ** 2))), 3),
        })
    return pd.DataFrame(rows)


def build_ww_runs_inventory(df: pd.DataFrame) -> pd.DataFrame:
    peaks = [("Wave 1", "2023-W33"), ("Wave 2", "2024-W10"), ("Wave 3", "2024-W52"), ("Wave 4", "2025-W40")]
    peak_idx = {name: int(df.index[df["iso_week_id"] == wk][0]) for name, wk in peaks}
    det = df["detected_10x_rpm"].values
    wks = df["iso_week_id"].values
    runs, in_run, s_i = [], False, 0
    for i, d in enumerate(det):
        if d == 1 and not in_run:
            in_run, s_i = True, i
        elif d != 1 and in_run:
            runs.append((s_i, i - 1)); in_run = False
    if in_run:
        runs.append((s_i, len(det) - 1))

    rows, run_num = [], 0
    for s_i, e_i in runs:
        length = e_i - s_i + 1
        if length < 2:
            continue
        run_num += 1
        assoc_wave, lead_weeks = "None (inter-epidemic or post-peak)", np.nan
        for wname, pidx in peak_idx.items():
            diff = pidx - s_i
            if 0 < diff <= 12:
                assoc_wave, lead_weeks = f"{wname} ({wks[pidx]})", int(diff)
                break
        rows.append({
            "run_id": run_num,
            "start_iso_week": wks[s_i],
            "end_iso_week": wks[e_i],
            "length_weeks": length,
            "associated_clinical_peak": assoc_wave,
            "lead_weeks_before_peak": lead_weeks,
            "spans_peak": any(s_i <= pidx <= e_i for pidx in peak_idx.values()),
        })
    return pd.DataFrame(rows)


def main():
    code_dir = Path(__file__).resolve().parent
    pkg_root = code_dir.parent

    ap = argparse.ArgumentParser(description="Hangzhou RSV Surveillance Regressions, Strictly Causal Forecasting & Figure S2")
    ap.add_argument("--config", default=str(pkg_root / "config" / "pipeline_config.json"))
    ap.add_argument("--data-dir", default=str(pkg_root / "data"))
    ap.add_argument("--results-dir", default=str(pkg_root / "results"))
    ap.add_argument("--fetch-weather", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data_dir, res_dir = Path(args.data_dir), Path(args.results_dir)
    tables_dir = res_dir / 'tables'
    fc_dir = res_dir / 'forecasting'
    fig_dir = res_dir / 'figures'
    for d in (tables_dir, fc_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = load_unified_dataset(data_dir, cfg, fetch_weather=args.fetch_weather)
    df.to_csv(tables_dir / "unified_weekly_dataset.csv", index=False)
    print(f"[data] Loaded {len(df)} ISO weeks ({df['iso_week_id'].iloc[0]}..{df['iso_week_id'].iloc[-1]}), "
          f"tested={int(df['tested'].sum())}, RSV pos={int(df['pos'].sum())}, WW sampled={int(df['ww_sampled'].sum())} weeks.")

    # 1. Table S1, Table 4A lag-specific GLMs, coverage-tier stratification, PMMoV QC & Freyja summary & ma3 peak sensitivity
    t1_df, top5_df, top5_half_df = compute_table_s1(data_dir)
    t1_df.to_csv(tables_dir / "table_s1_denominator_sensitivity.csv", index=False)
    top5_df.to_csv(tables_dir / "table_s1_excluded_top5_year_weeks.csv", index=False)
    top5_half_df.to_csv(tables_dir / "table_s1_excluded_top5_halfyear_weeks.csv", index=False)

    t4a_df = run_table4a_distributed_lag_glm(df)
    t4a_tier_df = run_table4a_tiered_coverage_glm(df)
    pcr_conc_df = run_pmmov_qc_and_freyja_summary(df, data_dir)
    ww_rob_df = run_table4_wastewater_robustness_sensitivity(df, data_dir)
    peak_sens_df = run_peak_delineation_sensitivity(df)
    phase_cov_df = run_wastewater_phase_coverage_summary(df, pkg_root)
    t4a_df.to_csv(tables_dir / "table4_wastewater_lag_glm.csv", index=False)
    t4a_tier_df.to_csv(tables_dir / "table4_wastewater_coverage_tiers_glm.csv", index=False)
    pcr_conc_df.to_csv(tables_dir / "wastewater_qc_and_freyja_summary.csv", index=False)
    ww_rob_df.to_csv(tables_dir / "table4_wastewater_robustness_sensitivity.csv", index=False)
    peak_sens_df.to_csv(tables_dir / "peak_delineation_sensitivity.csv", index=False)
    phase_cov_df.to_csv(tables_dir / "wastewater_phase_coverage_summary.csv", index=False)

    # 2. Strictly causal forecasting models + fixed equal-weight 50/50 ensembles
    _, dlnm_preds, dlnm_live = run_penalized_dlnm_evaluation_and_live(df, cfg)
    _, rt_post, rt_preds, rt_live, sub_rt, ww_sens, cal_summary, rt_tune_df = run_rt_models_and_live(df, cfg)
    rt_tune_df.to_csv(fc_dir / "rt_2023_damping_tuning.csv", index=False)
    ens_preds = build_ensembles(dlnm_preds, rt_preds)

    all_preds = pd.concat([dlnm_preds, rt_preds, ens_preds], ignore_index=True)
    all_104w = summarize_subset(all_preds, subset_weeks=None, label="Waves_2_4_104w")
    w4_weeks = df.loc[df["iso_week_id"] >= "2025-W31", "iso_week_id"].tolist()
    all_22w = summarize_subset(all_preds, subset_weeks=w4_weeks, label="Wave_4_22w")
    combined_metrics = pd.concat([all_104w, all_22w], ignore_index=True)

    # Save 6-decimal prediction CSVs
    for df_out, fn in (
        (dlnm_preds, "forecast_dlnm_predictions.csv"),
        (rt_preds, "forecast_rt_dual_predictions.csv"),
        (ens_preds, "forecast_ensemble_50_50_predictions.csv"),
    ):
        tmp = df_out.copy()
        for c in ("predicted", "lo95", "hi95", "predicted_obsNt_sensitivity"):
            tmp[c] = tmp[c].round(6)
        tmp.to_csv(fc_dir / fn, index=False)

    combined_metrics.to_csv(fc_dir / "forecast_evaluation_metrics.csv", index=False)
    rt_post.to_csv(fc_dir / "rt_posterior_overall_156w.csv", index=False)
    sub_rt.to_csv(fc_dir / "rt_posterior_subtype_113w.csv", index=False)
    pd.concat([dlnm_live, rt_live], ignore_index=True).to_csv(fc_dir / "forecast_live_next_1_2_4w.csv", index=False)
    ww_sens.to_csv(tables_dir / "wastewater_weighting_sensitivity.csv", index=False)
    build_ww_runs_inventory(df).to_csv(tables_dir / "wastewater_10x_positive_runs.csv", index=False)

    # 3. Pairwise DM tests & 5,000-rep circular block-bootstrap CIs
    def get_s(model, h, wks=None):
        g = all_preds[(all_preds["model"] == model) & (all_preds["horizon"] == h)]
        if wks is not None:
            g = g[g["iso_week_id"].isin(wks)]
        return g["observed"].values.astype(float), g["predicted"].values.astype(float)

    comp = {
        "calibration": cal_summary,
        "dlnm_alpha_selection_full": {},
        "dlnm_alpha_boundary_summary": {},
        "pairwise_tests": {},
        "rt_correlations": {},
        "regime_decomposition": {},
    }
    alpha_grid = sorted(float(x) for x in cfg["modeling"]["gam_alpha_grid"])
    a_lo, a_hi = alpha_grid[0], alpha_grid[-1]
    for m_key, m_name in (("full", "Penalized_Poisson_DLNM_full"), ("clinical", "Penalized_Poisson_DLNM_clinical")):
        lo_tot = hi_tot = n_tot = 0
        by_h = {}
        for h in (1, 2, 4):
            sub_a = dlnm_preds[(dlnm_preds["model"] == m_name) & (dlnm_preds["horizon"] == h)]
            vc = {str(k): int(v) for k, v in sub_a["selected_alpha"].value_counts().sort_index().items()}
            if m_key == "full":
                comp["dlnm_alpha_selection_full"][f"h{h}"] = vc
            lo_c = int((sub_a["selected_alpha"] == a_lo).sum())
            hi_c = int((sub_a["selected_alpha"] == a_hi).sum())
            n_c = int(len(sub_a))
            lo_tot += lo_c; hi_tot += hi_c; n_tot += n_c
            by_h[f"h{h}"] = {"n_folds": n_c, "lower_bound_hits": lo_c, "upper_bound_hits": hi_c, "total_boundary_hits": lo_c + hi_c}
        comp["dlnm_alpha_boundary_summary"][m_key] = {
            "grid_min": a_lo, "grid_max": a_hi, "total_folds": n_tot,
            "lower_bound_hits": lo_tot, "upper_bound_hits": hi_tot,
            "total_boundary_hits": lo_tot + hi_tot,
            "boundary_pct": round(100.0 * (lo_tot + hi_tot) / n_tot, 1),
            "by_horizon": by_h,
        }

    # Complete prespecified pairwise comparison family across h=1, 2, 4 (104w) + Wave 4 (22w)
    pairs = []
    dlnm_variants = [
        ("clin", "Penalized_Poisson_DLNM_clinical"),
        ("weather", "Penalized_Poisson_DLNM_weather"),
        ("ww", "Penalized_Poisson_DLNM_wastewater"),
        ("full", "Penalized_Poisson_DLNM_full"),
    ]
    for h in (1, 2, 4):
        for short, mod in dlnm_variants:
            pairs.append((f"104w_h{h}_dlnm_{short}_vs_lag_naive", mod, "Naive_LagCount_Persistence", h, None))
            pairs.append((f"104w_h{h}_dlnm_{short}_vs_rate_persist", mod, "Rate_Persistence_TrailingN", h, None))
        for short, mod in dlnm_variants[1:]:
            pairs.append((f"104w_h{h}_dlnm_{short}_vs_clin", mod, "Penalized_Poisson_DLNM_clinical", h, None))
        pairs.extend([
            (f"104w_h{h}_rt_clin_vs_lag_naive", "Rt_ClinicalOnly_Median", "Naive_LagCount_Persistence", h, None),
            (f"104w_h{h}_rt_clin_vs_rate_persist", "Rt_ClinicalOnly_Median", "Rate_Persistence_TrailingN", h, None),
            (f"104w_h{h}_rt_dual_vs_clin", "Rt_Dual_RPM_Median", "Rt_ClinicalOnly_Median", h, None),
            (f"104w_h{h}_ens_clin_vs_dlnm_clin", "Ensemble_50_50_Clinical", "Penalized_Poisson_DLNM_clinical", h, None),
            (f"104w_h{h}_ens_clin_vs_rt_clin", "Ensemble_50_50_Clinical", "Rt_ClinicalOnly_Median", h, None),
            (f"104w_h{h}_ens_clin_vs_lag_naive", "Ensemble_50_50_Clinical", "Naive_LagCount_Persistence", h, None),
            (f"104w_h{h}_ens_clin_vs_rate_persist", "Ensemble_50_50_Clinical", "Rate_Persistence_TrailingN", h, None),
            (f"104w_h{h}_ens_ww_vs_ens_clin", "Ensemble_50_50_Wastewater", "Ensemble_50_50_Clinical", h, None),
            (f"104w_h{h}_ens_ww_vs_lag_naive", "Ensemble_50_50_Wastewater", "Naive_LagCount_Persistence", h, None),
        ])
    # Post hoc Wave 4 (22w) h=1 suite
    pairs.extend([
        ("w4_h1_dlnm_ww_vs_clin", "Penalized_Poisson_DLNM_wastewater", "Penalized_Poisson_DLNM_clinical", 1, w4_weeks),
        ("w4_h1_dlnm_full_vs_clin", "Penalized_Poisson_DLNM_full", "Penalized_Poisson_DLNM_clinical", 1, w4_weeks),
        ("w4_h1_rt_dual_vs_clin", "Rt_Dual_RPM_Median", "Rt_ClinicalOnly_Median", 1, w4_weeks),
        ("w4_h1_ens_clin_vs_dlnm_clin", "Ensemble_50_50_Clinical", "Penalized_Poisson_DLNM_clinical", 1, w4_weeks),
        ("w4_h1_ens_clin_vs_rt_clin", "Ensemble_50_50_Clinical", "Rt_ClinicalOnly_Median", 1, w4_weeks),
        ("w4_h1_ens_clin_vs_lag_naive", "Ensemble_50_50_Clinical", "Naive_LagCount_Persistence", 1, w4_weeks),
        ("w4_h1_ens_clin_vs_rate_persist", "Ensemble_50_50_Clinical", "Rate_Persistence_TrailingN", 1, w4_weeks),
        ("w4_h1_ens_ww_vs_ens_clin", "Ensemble_50_50_Wastewater", "Ensemble_50_50_Clinical", 1, w4_weeks),
    ])
    for label, m1, m2, h, wks in pairs:
        obs, p1 = get_s(m1, h, wks)
        _, p2 = get_s(m2, h, wks)
        dm_s, dm_p = newey_west_dm_test(p1 - obs, p2 - obs, h)
        dr, lo, hi = circular_block_bootstrap_drmse(obs, p1, p2, block_len=4, n_boot=5000, seed=42)
        comp["pairwise_tests"][label] = {"delta_rmse": dr, "boot_lo95": lo, "boot_hi95": hi, "dm_stat": round(dm_s, 3), "dm_p": round(dm_p, 4)}

    # Benjamini-Hochberg multiplicity adjustment across the complete 104-week comparison family (m = 60 tests)
    fam_104 = [k for k in comp["pairwise_tests"] if k.startswith("104w_")]
    p_arr = [comp["pairwise_tests"][k]["dm_p"] for k in fam_104]
    order = np.argsort(p_arr)
    q_arr = [0.0] * len(fam_104)
    prev = 1.0
    for rank_desc in range(len(fam_104) - 1, -1, -1):
        idx = int(order[rank_desc])
        prev = min(prev, p_arr[idx] * len(fam_104) / (rank_desc + 1.0))
        q_arr[idx] = round(prev, 4)
    for k, qv in zip(fam_104, q_arr):
        comp["pairwise_tests"][k]["dm_q_bh_104w_family"] = qv
    comp["multiplicity_summary"] = {
        "n_104w_family_tests": len(fam_104),
        "n_nominal_p_lt_005": int(sum(1 for x in p_arr if x < 0.05)),
        "n_bh_q_lt_005": int(sum(1 for x in q_arr if x < 0.05)),
    }

    comp["rt_correlations"] = {
        "overall_156w_dual_vs_clin_r": round(float(np.corrcoef(rt_post["Rt_dual_rpm_med"], rt_post["Rt_clin_med"])[0, 1]), 4),
        "subtype_113w_A_dual_vs_clin_r": round(float(np.corrcoef(sub_rt["Rt_A_med"], sub_rt["Rt_A_clin_med"])[0, 1]), 4),
        "subtype_113w_B_dual_vs_clin_r": round(float(np.corrcoef(sub_rt["Rt_B_med"], sub_rt["Rt_B_clin_med"])[0, 1]), 4),
    }

    # Post hoc regime decomposition
    eval_df = df[df["iso_week_id"] >= "2024-W01"].reset_index(drop=True)
    ascent_wks, decline_wks = set(), set()
    for s_w, pk_w, e_w in (("2024-W02", "2024-W10", "2024-W18"), ("2024-W44", "2024-W52", "2025-W08"), ("2025-W32", "2025-W40", "2025-W48")):
        for w in eval_df["iso_week_id"]:
            if s_w <= w <= pk_w: ascent_wks.add(w)
            elif pk_w < w <= e_w: decline_wks.add(w)
    active_wks = ascent_wks | decline_wks
    offseason_wks = set(eval_df["iso_week_id"]) - active_wks
    for rname, rwks in (("offseason_53w", sorted(offseason_wks)), ("active_core_51w", sorted(active_wks)),
                        ("pre_peak_ascent_27w", sorted(ascent_wks)), ("post_peak_decline_24w", sorted(decline_wks))):
        rinfo = {"n_weeks": len(rwks), "obs_total": int(eval_df[eval_df["iso_week_id"].isin(rwks)]["pos"].sum())}
        for h in (1, 2, 4):
            obs, p_ww = get_s("Penalized_Poisson_DLNM_wastewater", h, rwks)
            _, p_nv = get_s("Naive_LagCount_Persistence", h, rwks)
            _, p_rt = get_s("Rt_Dual_RPM_Median", h, rwks)
            _, p_en = get_s("Ensemble_50_50_Clinical", h, rwks)
            dr, lo, hi = circular_block_bootstrap_drmse(obs, p_ww, p_nv, block_len=4, n_boot=5000, seed=42)
            rinfo[f"h{h}"] = {
                "ww_rmse": round(float(np.sqrt(np.mean((p_ww - obs) ** 2))), 3),
                "naive_rmse": round(float(np.sqrt(np.mean((p_nv - obs) ** 2))), 3),
                "ens_clin_rmse": round(float(np.sqrt(np.mean((p_en - obs) ** 2))), 3),
                "drmse_ww_minus_naive": dr, "boot_lo95": lo, "boot_hi95": hi,
                "ww_total": round(float(p_ww.sum()), 1), "naive_total": round(float(p_nv.sum()), 1),
                "rt_dual_total": round(float(p_rt.sum()), 1), "rt_dual_bias_per_wk": round(float(np.mean(p_rt - obs)), 2),
            }
        comp["regime_decomposition"][rname] = rinfo

    # Boundary-week 103-week sensitivity excluding final batch week 2025-W52 (tested Dec 24-25, 2025)
    wks_103 = df.loc[(df["iso_week_id"] >= "2024-W01") & (df["iso_week_id"] < "2025-W52"), "iso_week_id"].tolist()
    b103 = {}
    for mod in (
        "Naive_LagCount_Persistence", "Rate_Persistence_TrailingN",
        "Penalized_Poisson_DLNM_clinical", "Penalized_Poisson_DLNM_wastewater",
        "Rt_ClinicalOnly_Median", "Rt_Dual_RPM_Median",
        "Ensemble_50_50_Clinical", "Ensemble_50_50_Wastewater",
    ):
        b103[mod] = {}
        for h in (1, 2, 4):
            obs_b, pred_b = get_s(mod, h, wks_103)
            b103[mod][f"h{h}_rmse_103w"] = round(float(np.sqrt(np.mean((pred_b - obs_b) ** 2))), 3)
    comp["boundary_week_103w_sensitivity_excl_2025W52"] = b103

    (fc_dir / "forecast_comparison_stats.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    # 4. Generate the 4-panel Figure S2 preview directly from reproducible outputs.
    make_figure_s2(rt_post, sub_rt, all_preds, combined_metrics, fig_dir)

    print("\n=== TABLE 4A SAME-WEEK REPRODUCTION ===")
    print(t4a_df[t4a_df["lag_weeks"] == 0].to_string(index=False))
    print("\n=== TABLE 4 EXPLORATORY COVERAGE TIERS (LAG 0 & +1) ===")
    print(t4a_tier_df.to_string(index=False))
    print("\n=== STRICTLY CAUSAL EVALUATION METRICS (104w & Wave 4 22w) ===")
    print(combined_metrics.to_string(index=False))
    print(f"\n[done] All reproduced tables, forecasting benchmarks, and Figure S2 saved under: {res_dir}")


if __name__ == "__main__":
    main()
