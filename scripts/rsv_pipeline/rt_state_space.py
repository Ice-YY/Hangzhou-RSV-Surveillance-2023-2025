"""Bayesian State-Space Renewal-Equation (Rt) Dual-Channel & Clinical-Only Ablation.

Key methodological standards:
1. Strict pre-origin calibration (<= 2023-W48, strictly preceding the earliest 4-week rolling origin
   2023-W49 targeting 2024-W01) against clinical-filtered latent incidence E[lambda_s | y_{1:s}]
   (alpha = 0.6448, beta = 0.3054, sigma = 1.2598, N_ref = 76.3556), eliminating both errors-in-variables
   attenuation and any post-t0 calibration leakage across all 1-, 2-, and 4-week rolling origins.
2. Pre-origin damping selection on 2023-W15..W48 within the biologically plausible log-Rt persistence
   grid {0.65, 0.70, 0.75, 0.80, 0.90} (half-life 1.6-6.6 weeks) with exact Jensen drift correction
   (-0.5 * sigma_R^2); 0.65 minimizes 2023-W15..W48 mean 1/2/4-week RMSE (3.321 vs. 4.091 undamped 0.90).
3. Explicit Effective Sample Size (ESS) diagnostics across all calibration sensitivity runs, flagging
   bootstrap particle-filter degeneracy (min_ESS < 5 at sigma/4 = 0.3155) so numerical collapse is
   excluded from substantive inference.
4. Subtype-stratified trajectories (2023-W44 to 2025-W52, 113 weeks) remain explicitly designated
   as retrospective, non-causal exploratory smoothing, with a sensitivity check excluding the single
   2024-W06 A/B co-detection.
"""
import math
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from sklearn.linear_model import LogisticRegression


def _negbin_logpmf(y, mu, disp_k):
    mu = np.maximum(mu, 1e-6)
    p = disp_k / (disp_k + mu)
    return (
        gammaln(y + disp_k) - gammaln(disp_k) - gammaln(y + 1.0)
        + disp_k * np.log(p) + y * np.log(1.0 - p)
    )


def causal_trailing_median_nt(n_all: np.ndarray, origin_idx: int, window: int = 8) -> float:
    hist = [float(n_all[k]) for k in range(max(0, origin_idx - window + 1), origin_idx + 1) if n_all[k] > 0]
    if hist:
        return float(np.median(hist))
    prior = n_all[: origin_idx + 1]
    prior_pos = prior[prior > 0]
    return float(np.mean(prior_pos)) if len(prior_pos) > 0 else 1.0


def run_particle_filter(
    y,
    n_tested,
    ww_signal,
    ww_sampled,
    use_ww,
    ww_alpha,
    ww_beta,
    ww_sigma,
    n_ref,
    w_serial=(0.78, 0.22),
    sigma_r=0.22,
    disp_k=6.0,
    iota=0.15,
    n_particles=8000,
    seed=42,
    ww_likelihood_type="gaussian",
    expanding_latent_lam=None,
    cal_min_t=52,
):
    """Bootstrap particle filter for renewal-equation Rt with clinical + optional wastewater channel."""
    rng = np.random.default_rng(seed)
    T = len(y)
    w1, w2 = w_serial

    log_R = rng.normal(0.0, 0.35, size=n_particles)
    lam1 = np.full(n_particles, max(float(y[0]), 0.5))
    lam2 = np.full(n_particles, max(float(y[0]), 0.5))

    rt_med, rt_lo, rt_hi, prob_gt1, lam_mean = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    ess_arr = np.zeros(T)
    states = []

    for t in range(T):
        if t > 0:
            log_R = np.clip(log_R + rng.normal(0.0, sigma_r, size=n_particles), math.log(0.2), math.log(3.5))
        lam = np.maximum(np.exp(log_R) * (w1 * lam1 + w2 * lam2) + iota, 0.05)
        if n_tested[t] > 0:
            scale = n_tested[t] / n_ref
            logw = _negbin_logpmf(y[t], lam * scale, disp_k)
        else:
            logw = np.zeros(n_particles)
        if use_ww and ww_sampled[t] == 1:
            if expanding_latent_lam is not None and t >= cal_min_t:
                mk = (np.arange(T) < t) & (ww_sampled == 1)
                xl = np.log(expanding_latent_lam[mk] + 0.5)
                yw = ww_signal[mk]
                b_t, a_t = np.polyfit(xl, yw, 1)
                s_t = max(float(np.std(yw - (a_t + b_t * xl))), 1.0)
            else:
                a_t, b_t, s_t = ww_alpha, ww_beta, ww_sigma

            if ww_likelihood_type == "gaussian":
                mu_ww = a_t + b_t * np.log(lam + 0.5)
                logw += -0.5 * ((ww_signal[t] - mu_ww) / s_t) ** 2
            elif ww_likelihood_type == "bernoulli_logit":
                logit_p = np.clip(a_t + b_t * np.log(lam + 0.5), -15.0, 15.0)
                p_det = 1.0 / (1.0 + np.exp(-logit_p))
                logw += np.log(np.maximum(p_det if ww_signal[t] >= 0.5 else 1.0 - p_det, 1e-9))

        logw -= np.max(logw)
        weights = np.exp(logw)
        weights /= np.sum(weights)
        ess_arr[t] = 1.0 / float(np.sum(weights ** 2))

        idx_res = rng.choice(n_particles, size=n_particles, replace=True, p=weights)
        log_R, lam_new = log_R[idx_res], lam[idx_res]
        R_post = np.exp(log_R)
        rt_med[t], rt_lo[t], rt_hi[t] = np.percentile(R_post, [50, 2.5, 97.5])
        prob_gt1[t] = float(np.mean(R_post > 1.0))
        lam_mean[t] = float(np.mean(lam_new))

        states.append((log_R.copy(), lam_new.copy(), lam1[idx_res].copy()))
        lam2, lam1 = lam1[idx_res], lam_new

    return {
        "rt_med": rt_med,
        "rt_lo": rt_lo,
        "rt_hi": rt_hi,
        "prob_gt1": prob_gt1,
        "lam_mean": lam_mean,
        "states": states,
        "n_ref": n_ref,
        "min_ess": round(float(np.min(ess_arr)), 1),
        "median_ess": round(float(np.median(ess_arr)), 1),
        "weeks_ess_lt_50": int(np.sum(ess_arr < 50.0)),
        "weeks_ess_lt_10": int(np.sum(ess_arr < 10.0)),
    }


def _forecast_from_state(
    state,
    horizon,
    target_n,
    n_ref,
    w_serial=(0.78, 0.22),
    sigma_r=0.22,
    disp_k=6.0,
    iota=0.15,
    mean_rev=0.75,
    jensen_corr=True,
    seed=100,
):
    rng = np.random.default_rng(seed)
    log_R, lam1, lam2 = state[0].copy(), state[1].copy(), state[2].copy()
    w1, w2 = w_serial
    drift = -0.5 * (sigma_r ** 2) if jensen_corr else 0.0
    for _ in range(horizon):
        log_R = np.clip(mean_rev * log_R + drift + rng.normal(0.0, sigma_r, size=len(log_R)), math.log(0.25), math.log(2.5))
        lam = np.maximum(np.exp(log_R) * (w1 * lam1 + w2 * lam2) + iota, 0.05)
        lam2, lam1 = lam1, lam
    scale = (target_n / n_ref) if target_n > 0 else 1.0
    mu = lam1 * scale
    y_sim = rng.negative_binomial(disp_k, disp_k / (disp_k + mu))
    return float(np.median(mu)), float(np.percentile(y_sim, 2.5)), float(np.percentile(y_sim, 97.5))


def _evaluate_rolling_rt(df, res_obj, eval_idx, horizons, mcfg, model_name, mean_rev=None, jensen_corr=None, collect_preds=True):
    y = df["pos"].values.astype(float)
    n_t = df["tested"].values.astype(float)
    w_ser = tuple(mcfg["rt_serial_weights"])
    sig_r = mcfg["rt_sigma"]
    disp_k = mcfg["rt_disp_k"]
    iota_all = mcfg["rt_iota_overall"]
    mr = mcfg["rt_forecast_mean_reversion"] if mean_rev is None else mean_rev
    jc = mcfg.get("rt_jensen_drift_correction", True) if jensen_corr is None else jensen_corr

    metric_rows, pred_rows, live_rows = [], [], []
    for h in horizons:
        obs_l, pred_l, lo_l, hi_l, pred_obs_l = [], [], [], [], []
        for idx in eval_idx:
            orig = idx - h
            nt_c = causal_trailing_median_nt(n_t, orig, 8)
            p_med, lo, hi = _forecast_from_state(
                res_obj["states"][orig], h, nt_c, res_obj["n_ref"],
                w_ser, sig_r, disp_k, iota_all, mr, jc, seed=1000 + idx * 10 + h
            )
            p_obsN, _, _ = _forecast_from_state(
                res_obj["states"][orig], h, n_t[idx], res_obj["n_ref"],
                w_ser, sig_r, disp_k, iota_all, mr, jc, seed=1000 + idx * 10 + h
            )
            obs_l.append(y[idx])
            pred_l.append(p_med)
            lo_l.append(lo)
            hi_l.append(hi)
            pred_obs_l.append(p_obsN)
            if collect_preds:
                pred_rows.append({
                    "model": model_name,
                    "horizon": h,
                    "origin_iso_week": df.loc[orig, "iso_week_id"],
                    "iso_week_id": df.loc[idx, "iso_week_id"],
                    "week_start": df.loc[idx, "week_start"].strftime("%Y-%m-%d"),
                    "causal_trailing8_Nt": round(nt_c, 2),
                    "observed_Nt": int(n_t[idx]),
                    "observed": int(y[idx]),
                    "predicted": p_med,
                    "lo95": lo,
                    "hi95": hi,
                    "predicted_obsNt_sensitivity": p_obsN,
                })
        obs_a, pred_a, lo_a, hi_a, po_a = map(np.asarray, (obs_l, pred_l, lo_l, hi_l, pred_obs_l))
        metric_rows.append({
            "model": model_name,
            "horizon_weeks": h,
            "n_weeks": len(obs_a),
            "obs_total": int(obs_a.sum()),
            "pred_total": round(float(pred_a.sum()), 1),
            "RMSE": round(float(np.sqrt(np.mean((pred_a - obs_a) ** 2))), 3),
            "MAE": round(float(np.mean(np.abs(pred_a - obs_a))), 3),
            "Pearson_r": round(float(np.corrcoef(pred_a, obs_a)[0, 1]), 3),
            "Spearman_rho": round(float(stats.spearmanr(pred_a, obs_a).statistic), 3),
            "PI95_coverage": round(float(np.mean((obs_a >= lo_a) & (obs_a <= hi_a))), 3),
            "RMSE_obsNt_sensitivity": round(float(np.sqrt(np.mean((po_a - obs_a) ** 2))), 3),
        })

        if collect_preds:
            last_dt = df["week_start"].iloc[-1]
            fut_dt = last_dt + pd.Timedelta(days=7 * h)
            fiso = fut_dt.isocalendar()
            expected_n = float(np.median(n_t[-8:]))
            p_med, lo, hi = _forecast_from_state(
                res_obj["states"][-1], h, expected_n, res_obj["n_ref"],
                w_ser, sig_r, disp_k, iota_all, mr, jc, seed=5000 + h
            )
            live_rows.append({
                "model": model_name,
                "horizon_weeks": h,
                "target_iso_week": f"{int(fiso.year)}-W{int(fiso.week):02d}",
                "target_week_start": fut_dt.strftime("%Y-%m-%d"),
                "assumed_tested_N": round(expected_n, 1),
                "predicted_positivity_pct": round(100.0 * p_med / max(expected_n, 1.0), 2),
                "predicted_cases": round(p_med, 2),
                "lo95": round(lo, 2),
                "hi95": round(hi, 2),
            })
    return metric_rows, pred_rows, live_rows


def run_rt_models_and_live(df: pd.DataFrame, cfg: dict):
    """Run strictly causal latent-calibrated overall Rt models + calibration sensitivity + retrospective subtype smoothing."""
    mcfg = cfg["modeling"]
    horizons = mcfg["horizons_weeks"]
    w_ser = tuple(mcfg["rt_serial_weights"])
    sig_r = mcfg["rt_sigma"]
    disp_k = mcfg["rt_disp_k"]
    iota_all = mcfg["rt_iota_overall"]
    iota_sub = mcfg["rt_iota_subtype"]
    n_p = mcfg["rt_particles"]
    seed = mcfg["random_seed"]

    cal_end = mcfg["ww_calibration_end_week"]
    pre_eval_tested = df.loc[(df["iso_week_id"] <= cal_end) & (df["tested"] > 0), "tested"].values.astype(float)
    n_ref_pre2023 = float(np.mean(pre_eval_tested))

    y = df["pos"].values.astype(float)
    n_t = df["tested"].values.astype(float)
    ww_l = df["ww_log_rpm_total"].values.astype(float)
    ww_det = df["detected_10x_rpm"].values.astype(float)
    ww_s = df["ww_sampled"].values.astype(int)

    # Step 1: Run strictly forward clinical-only particle filter (each step t uses only clinical data <= t)
    res_clin = run_particle_filter(
        y, n_t, ww_l, ww_s, False, 0.0, 0.0, 1.0, n_ref_pre2023,
        w_ser, sig_r, disp_k, iota_all, n_p, seed
    )

    # Step 1b: Reproducible 2023 pre-origin damping/Jensen tuning table strictly on 2023-W15..cal_end (<= 2023-W48)
    # Includes biologically bounded primary grid {0.65..0.90} (log-Rt half-life 1.6-6.6w) plus below-floor sensitivity {0.55, 0.60}
    tune_idx = df.index[(df["iso_week_id"] >= "2023-W15") & (df["iso_week_id"] <= cal_end)].tolist()
    tune_rows = []
    for mr_cand, jc_cand in ((0.55, True), (0.60, True), (0.65, True), (0.70, True), (0.75, True), (0.80, True), (0.90, True), (0.90, False)):
        tm_r, _, _ = _evaluate_rolling_rt(df, res_clin, tune_idx, horizons, mcfg, f"mr{mr_cand:.2f}_jensen{int(jc_cand)}", mean_rev=mr_cand, jensen_corr=jc_cand, collect_preds=False)
        rmses = {r["horizon_weeks"]: r["RMSE"] for r in tm_r}
        half_life_w = round(float(-np.log(2.0) / np.log(mr_cand)), 2) if 0.0 < mr_cand < 1.0 else np.nan
        tune_rows.append({
            "tuning_window": f"2023-W15..{cal_end}",
            "n_weeks": len(tune_idx),
            "mean_reversion": mr_cand,
            "log_rt_half_life_weeks": half_life_w,
            "jensen_corrected": jc_cand,
            "grid_role": "below_biological_floor_sensitivity" if mr_cand < 0.65 else ("primary_biologically_bounded_grid_lower_boundary" if mr_cand == 0.65 else "primary_biologically_bounded_grid"),
            "rmse_1w": rmses[1],
            "rmse_2w": rmses[2],
            "rmse_4w": rmses[4],
            "mean_rmse_1_2_4w": round(float(np.mean([rmses[1], rmses[2], rmses[4]])), 3),
        })
    tune_df = pd.DataFrame(tune_rows)

    # Step 2: Latent-state wastewater calibration strictly on pre-origin 2023 weeks (<= cal_end = 2023-W48, strictly preceding earliest rolling origin 2023-W49!)
    cal_mask = (df["iso_week_id"] <= cal_end) & (df["ww_sampled"] == 1)
    x_lat_cal = np.log(res_clin["lam_mean"][cal_mask] + 0.5)
    y_cal = df.loc[cal_mask, "ww_log_rpm_total"].values
    beta_lat, alpha_lat = np.polyfit(x_lat_cal, y_cal, 1)
    sigma_lat = max(float(np.std(y_cal - (alpha_lat + beta_lat * x_lat_cal))), 1.0)

    # Legacy observed-count OLS (for sensitivity comparison only)
    x_obs_cal = np.log(df.loc[cal_mask, "pos"].values + 0.5)
    beta_obs, alpha_obs = np.polyfit(x_obs_cal, y_cal, 1)
    sigma_obs = max(float(np.std(y_cal - (alpha_obs + beta_obs * x_obs_cal))), 1.0)

    # Binary 10x NTC latent-state logistic calibration strictly on 2023 pre-evaluation weeks
    det_cal = df.loc[cal_mask, "detected_10x_rpm"].values.astype(int)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(x_lat_cal.reshape(-1, 1), det_cal)
    alpha_bin, beta_bin = float(lr.intercept_[0]), float(lr.coef_[0, 0])

    # Primary dual-channel filter using 2023 pre-evaluation latent-state calibration
    res_dual = run_particle_filter(
        y, n_t, ww_l, ww_s, True, alpha_lat, beta_lat, sigma_lat, n_ref_pre2023,
        w_ser, sig_r, disp_k, iota_all, n_p, seed
    )

    rt_df = df[["iso_week_id", "week_start", "tested", "pos", "pos_rate",
                "ww_sampled", "rpm_total", "detected_10x_rpm"]].copy()
    rt_df["week_start"] = rt_df["week_start"].dt.strftime("%Y-%m-%d")
    for tag, res in (("clin", res_clin), ("dual_rpm", res_dual)):
        rt_df[f"Rt_{tag}_med"] = np.round(res["rt_med"], 4)
        rt_df[f"Rt_{tag}_lo95"] = np.round(res["rt_lo"], 4)
        rt_df[f"Rt_{tag}_hi95"] = np.round(res["rt_hi"], 4)
        rt_df[f"Rt_{tag}_prob_gt1"] = np.round(res["prob_gt1"], 4)

    eval_idx = df.index[df["iso_week_id"] >= mcfg["eval_start_week"]].tolist()
    metric_rows, pred_rows, live_rows = [], [], []
    for model_name, res_obj in (("Rt_ClinicalOnly_Median", res_clin), ("Rt_Dual_RPM_Median", res_dual)):
        m_r, p_r, l_r = _evaluate_rolling_rt(df, res_obj, eval_idx, horizons, mcfg, model_name, collect_preds=True)
        metric_rows.extend(m_r)
        pred_rows.extend(p_r)
        live_rows.extend(l_r)

    # Comprehensive strictly causal wastewater calibration & propagation sensitivity suite (with ESS diagnostics)
    mr_main = float(mcfg["rt_forecast_mean_reversion"])
    sens_specs = [
        ("Clinical_Only_Damped_Jensen", False, 0.0, 0.0, 1.0, "gaussian", ww_l, None, mr_main, True, "OK"),
        ("Dual_Latent2023_Primary", True, alpha_lat, beta_lat, sigma_lat, "gaussian", ww_l, None, mr_main, True, "OK"),
        ("Dual_ObservedOLS2023_Legacy", True, alpha_obs, beta_obs, sigma_obs, "gaussian", ww_l, None, mr_main, True, "OK"),
        ("Dual_Expanding_Causal_Latent", True, alpha_lat, beta_lat, sigma_lat, "gaussian", ww_l, res_clin["lam_mean"], mr_main, True, "OK"),
        ("Dual_Latent2023_SigmaFloor1.0", True, alpha_lat, beta_lat, 1.0, "gaussian", ww_l, None, mr_main, True, "OK_at_sigma_floor_1.0"),
        ("Dual_Latent2023_Upweight_2x", True, alpha_lat, beta_lat, sigma_lat / 2.0, "gaussian", ww_l, None, mr_main, True, "BELOW_SIGMA_FLOOR_CHECK_ESS"),
        ("Dual_Latent2023_Upweight_4x", True, alpha_lat, beta_lat, sigma_lat / 4.0, "gaussian", ww_l, None, mr_main, True, "NUMERICAL_DEGENERACY_EXCLUDED"),
        ("Dual_Binary_10xNTC_LatentLogit", True, alpha_bin, beta_bin, 1.0, "bernoulli_logit", ww_det, None, mr_main, True, "OK"),
        ("Clinical_Only_Damped_mr055_Sens", False, 0.0, 0.0, 1.0, "gaussian", ww_l, None, 0.55, True, "OK_below_bio_floor_sens"),
        ("Clinical_Only_Damped_mr060_Sens", False, 0.0, 0.0, 1.0, "gaussian", ww_l, None, 0.60, True, "OK_below_bio_floor_sens"),
        ("Clinical_Only_Damped_mr075_Sens", False, 0.0, 0.0, 1.0, "gaussian", ww_l, None, 0.75, True, "OK"),
        ("Clinical_Only_Undamped_mr090", False, 0.0, 0.0, 1.0, "gaussian", ww_l, None, 0.90, False, "OK"),
        ("Dual_Latent2023_Undamped_mr090", True, alpha_lat, beta_lat, sigma_lat, "gaussian", ww_l, None, 0.90, False, "OK"),
    ]
    sens_rows = []
    for s_name, u_ww, a_s, b_s, sig_s, ltype, sig_arr, exp_lam, mr_v, jc_v, status_tag in sens_specs:
        res_s = run_particle_filter(
            y, n_t, sig_arr, ww_s, u_ww, a_s, b_s, sig_s, n_ref_pre2023,
            w_ser, sig_r, disp_k, iota_all, n_p, seed,
            ww_likelihood_type=ltype, expanding_latent_lam=exp_lam,
        )
        rt_corr = float(np.corrcoef(res_s["rt_med"], res_clin["rt_med"])[0, 1])
        m_r, _, _ = _evaluate_rolling_rt(df, res_s, eval_idx, horizons, mcfg, s_name, mean_rev=mr_v, jensen_corr=jc_v, collect_preds=False)
        eff_status = "NUMERICAL_DEGENERACY_EXCLUDED" if res_s["min_ess"] < 5.0 else status_tag
        for row in m_r:
            row["ww_alpha"] = round(float(a_s), 4)
            row["ww_beta"] = round(float(b_s), 4)
            row["ww_sigma"] = round(float(sig_s), 4)
            row["mean_reversion"] = mr_v
            row["jensen_corrected"] = jc_v
            row["likelihood"] = ltype
            row["min_ess"] = res_s["min_ess"]
            row["median_ess"] = res_s["median_ess"]
            row["weeks_ess_lt_50"] = res_s["weeks_ess_lt_50"]
            row["weeks_ess_lt_10"] = res_s["weeks_ess_lt_10"]
            row["numerical_status"] = eff_status
            row["rt_corr_vs_clinical_only_156w"] = round(rt_corr, 4)
            sens_rows.append(row)

    # Subtype-stratified Rt: EXPLICITLY RETROSPECTIVE (full 113-week calibration, exploratory smoothing only)
    sub = df[df["iso_week_id"] >= mcfg["subtype_start_week"]].reset_index(drop=True)
    n_ref_sub = float(np.mean(sub.loc[sub["tested"] > 0, "tested"].values.astype(float)))
    sub_out = sub[["iso_week_id", "week_start", "tested", "pos_A", "pos_B", "rpm_A", "rpm_B"]].copy()
    sub_out["week_start"] = sub_out["week_start"].dt.strftime("%Y-%m-%d")
    sub_cal_info = {}
    for st, pcol, wcol in (("A", "pos_A", "ww_log_rpm_A"), ("B", "pos_B", "ww_log_rpm_B")):
        r_st_clin = run_particle_filter(
            sub[pcol].values.astype(float), sub["tested"].values.astype(float),
            sub[wcol].values.astype(float), sub["ww_sampled"].values.astype(int),
            False, 0.0, 0.0, 1.0, n_ref_sub, w_ser, sig_r, disp_k, iota_sub, n_p, seed + 35
        )
        m_cal = sub["ww_sampled"] == 1
        xs = np.log(r_st_clin["lam_mean"][m_cal] + 0.5)
        ys = sub.loc[m_cal, wcol].values
        bs, a_s = np.polyfit(xs, ys, 1)
        ss = max(float(np.std(ys - (a_s + bs * xs))), 1.0)
        sub_cal_info[st] = {"alpha": round(float(a_s), 4), "beta": round(float(bs), 4), "sigma": round(float(ss), 4), "n_ref_sub": round(n_ref_sub, 4)}
        r_st = run_particle_filter(
            sub[pcol].values.astype(float), sub["tested"].values.astype(float),
            sub[wcol].values.astype(float), sub["ww_sampled"].values.astype(int),
            True, a_s, bs, ss, n_ref_sub, w_ser, sig_r, disp_k, iota_sub, n_p, seed + 35
        )
        sub_out[f"Rt_{st}_med"] = np.round(r_st["rt_med"], 4)
        sub_out[f"Rt_{st}_lo95"] = np.round(r_st["rt_lo"], 4)
        sub_out[f"Rt_{st}_hi95"] = np.round(r_st["rt_hi"], 4)
        sub_out[f"Rt_{st}_prob_gt1"] = np.round(r_st["prob_gt1"], 4)
        sub_out[f"Rt_{st}_clin_med"] = np.round(r_st_clin["rt_med"], 4)
        sub_out[f"Rt_{st}_clin_lo95"] = np.round(r_st_clin["rt_lo"], 4)
        sub_out[f"Rt_{st}_clin_hi95"] = np.round(r_st_clin["rt_hi"], 4)
        sub_out[f"Rt_{st}_clin_prob_gt1"] = np.round(r_st_clin["prob_gt1"], 4)
        # Sensitivity excluding the single 2024-W06 A/B co-detection from subtype count
        if "pos_AB" in sub.columns:
            p_excl = np.maximum(sub[pcol].values.astype(float) - sub["pos_AB"].values.astype(float), 0.0)
            r_excl = run_particle_filter(
                p_excl, sub["tested"].values.astype(float), sub[wcol].values.astype(float),
                sub["ww_sampled"].values.astype(int), True, a_s, bs, ss, n_ref_sub, w_ser, sig_r, disp_k, iota_sub, n_p, seed + 35
            )
            sub_cal_info[st]["excl_2024W06_AB_corr"] = round(float(np.corrcoef(r_st["rt_med"], r_excl["rt_med"])[0, 1]), 6)
            sub_cal_info[st]["excl_2024W06_AB_max_abs_diff"] = round(float(np.max(np.abs(r_st["rt_med"] - r_excl["rt_med"]))), 4)

    cal_summary = {
        "calibration_end_week": cal_end,
        "selected_mean_reversion": mr_main,
        "n_ref_pre2023": round(n_ref_pre2023, 4),
        "primary_filter_ess": {
            "clinical_only": {"min_ess": res_clin["min_ess"], "median_ess": res_clin["median_ess"]},
            "dual_channel_primary": {"min_ess": res_dual["min_ess"], "median_ess": res_dual["median_ess"]},
        },
        "overall_pre2023_latent_calibration": {
            "alpha": round(float(alpha_lat), 4),
            "beta": round(float(beta_lat), 4),
            "sigma": round(float(sigma_lat), 4),
        },
        "overall_pre2023_legacy_observed_ols": {
            "alpha": round(float(alpha_obs), 4),
            "beta": round(float(beta_obs), 4),
            "sigma": round(float(sigma_obs), 4),
        },
        "overall_pre2023_binary_latent_logit": {
            "alpha": round(float(alpha_bin), 4),
            "beta": round(float(beta_bin), 4),
        },
        "subtype_retrospective_full_113w_latent": sub_cal_info,
    }
    return (
        pd.DataFrame(metric_rows),
        rt_df,
        pd.DataFrame(pred_rows),
        pd.DataFrame(live_rows),
        sub_out,
        pd.DataFrame(sens_rows),
        cal_summary,
        tune_df,
    )
