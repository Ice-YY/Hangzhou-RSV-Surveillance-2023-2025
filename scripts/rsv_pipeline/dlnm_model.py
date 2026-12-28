"""Ridge-penalized Poisson distributed-lag nonlinear model (Penalized Poisson DLNM) + Rolling Naive Persistence.

All feature transformations (including temperature and absolute-humidity centering/scaling prior to
quadratic expansion), hyperparameter tuning, overdispersion estimation, point forecasts, and 95%
prediction intervals at forecast origin t0 = t - h are strictly causal (zero post-t0 information).
"""
import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def causal_trailing_median_nt(n_all: np.ndarray, origin_idx: int, window: int = 8) -> float:
    """Strictly causal trailing 8-week median sentinel tested volume available at forecast origin t - h."""
    hist = [float(n_all[k]) for k in range(max(0, origin_idx - window + 1), origin_idx + 1) if n_all[k] > 0]
    if hist:
        return float(np.median(hist))
    prior = n_all[: origin_idx + 1]
    prior_pos = prior[prior > 0]
    return float(np.mean(prior_pos)) if len(prior_pos) > 0 else 1.0


def build_dlnm_features(
    df: pd.DataFrame,
    horizon: int,
    mode: str = "full",
    temp_stats: tuple | None = None,
    ah_stats: tuple | None = None,
) -> pd.DataFrame:
    """Build strictly causal distributed-lag nonlinear features available at forecast origin t - h.

    temp_stats = (mean, std) and ah_stats = (mean, std) MUST be computed strictly from
    training weeks <= t0 = t - h prior to quadratic basis expansion so no future information
    enters quadratic meteorological cross-bases.
    """
    feats = pd.DataFrame(index=df.index)
    feats["sin1"], feats["cos1"] = df["sin1"], df["cos1"]
    feats["sin2"], feats["cos2"] = df["sin2"], df["cos2"]

    log_rate = np.log(df["pos_rate"] + 0.005)
    for k in range(horizon, horizon + 4):
        feats[f"clin_lr_lag{k}"] = log_rate.shift(k)
    feats[f"clin_roll4_lag{horizon}"] = df["pos_rate"].rolling(4, min_periods=1).mean().shift(horizon)
    feats[f"clin_trend_lag{horizon}"] = (log_rate - log_rate.shift(3)).shift(horizon)

    lags = list(range(horizon, horizon + 4))
    w_const = np.ones(4) / 4.0
    w_lin = np.linspace(1.0, 0.25, 4)
    w_lin /= w_lin.sum()

    if mode in ("weather", "full"):
        if temp_stats is None or ah_stats is None:
            raise ValueError("temp_stats and ah_stats must be provided from strictly causal training slice <= t0.")
        t_mean, t_sd = temp_stats
        ah_mean, ah_sd = ah_stats
        t_std = (df["temp_mean"] - t_mean) / max(t_sd, 1e-6)
        ah_std = (df["abs_humidity_gm3"] - ah_mean) / max(ah_sd, 1e-6)
        pr_std = np.log1p(df["precip_sum"].clip(lower=0.0))
        for name, series in (("temp", t_std), ("ah", ah_std)):
            mat = np.column_stack([series.shift(k).values for k in lags])
            mat2 = mat ** 2
            feats[f"{name}_lin_c"] = mat @ w_const
            feats[f"{name}_lin_d"] = mat @ w_lin
            feats[f"{name}_quad_c"] = mat2 @ w_const
            feats[f"{name}_quad_d"] = mat2 @ w_lin
        feats["precip_c"] = np.column_stack([pr_std.shift(k).values for k in lags]) @ w_const

    if mode in ("wastewater", "full"):
        feats["ww_rpm_tot_w"] = np.column_stack([df["ww_log_rpm_total"].shift(k).values for k in lags]) @ w_lin
        feats["ww_rpm_A_w"] = np.column_stack([df["ww_log_rpm_A"].shift(k).values for k in lags]) @ w_lin
        feats["ww_rpm_B_w"] = np.column_stack([df["ww_log_rpm_B"].shift(k).values for k in lags]) @ w_lin
        feats["ww_det10x_rpm_sum"] = np.column_stack([df["detected_10x_rpm"].shift(k).values for k in lags]).sum(axis=1)

    return feats


def _fit_best_poisson(X_tr, y_tr, w_tr, y_cnt_tr, alpha_grid):
    best_alpha, best_err = 1.0, 1e18
    split_pt = max(16, len(y_tr) - 12)
    for alpha in alpha_grid:
        pipe = Pipeline([("sc", StandardScaler()), ("reg", PoissonRegressor(alpha=alpha, max_iter=1000))])
        pipe.fit(X_tr[:split_pt], y_tr[:split_pt], reg__sample_weight=w_tr[:split_pt])
        p_val = np.clip(pipe.predict(X_tr[split_pt:]) * w_tr[split_pt:], 0, None)
        err = float(np.sqrt(np.mean((p_val - y_cnt_tr[split_pt:]) ** 2)))
        if err < best_err:
            best_err, best_alpha = err, alpha
    pipe = Pipeline([("sc", StandardScaler()), ("reg", PoissonRegressor(alpha=best_alpha, max_iter=1000))])
    pipe.fit(X_tr, y_tr, reg__sample_weight=w_tr)
    tr_pred = np.clip(pipe.predict(X_tr) * w_tr, 0.1, None)
    # Note: empirical Pearson overdispersion divides by |T_t0| (np.mean) rather than effective df (n - p_eff); may modestly tighten early-fold PIs.
    phi = max(1.0, float(np.mean(((y_cnt_tr - tr_pred) ** 2) / tr_pred)))
    return pipe, best_alpha, phi


def run_penalized_dlnm_evaluation_and_live(df: pd.DataFrame, cfg: dict):
    """Run strictly causal rolling-origin evaluation (Naive Persistence + 2x2 Penalized Poisson DLNM ablation)."""
    mcfg = cfg["modeling"]
    horizons = mcfg["horizons_weeks"]
    alpha_grid = mcfg["gam_alpha_grid"]
    eval_start = mcfg["eval_start_week"]
    eval_idx = df.index[df["iso_week_id"] >= eval_start].tolist()

    y_all = df["pos"].values.astype(float)
    n_all = df["tested"].values.astype(float)
    rate_all = df["pos_rate"].values.astype(float)

    pred_rows, metric_rows, live_rows = [], [], []

    for h in horizons:
        # 1a. Standard lag-count persistence benchmark: y_hat_t = y_{t-h}
        obs_c, pred_c = [], []
        for idx in eval_idx:
            orig = idx - h
            nt_c = causal_trailing_median_nt(n_all, orig, 8)
            p_lag = float(y_all[orig])
            obs_c.append(y_all[idx])
            pred_c.append(p_lag)
            pred_rows.append({
                "model": "Naive_LagCount_Persistence",
                "horizon": h,
                "origin_iso_week": df.loc[orig, "iso_week_id"],
                "iso_week_id": df.loc[idx, "iso_week_id"],
                "week_start": df.loc[idx, "week_start"].strftime("%Y-%m-%d"),
                "causal_trailing8_Nt": round(nt_c, 2),
                "observed_Nt": int(n_all[idx]),
                "observed": int(y_all[idx]),
                "predicted": p_lag,
                "lo95": np.nan,
                "hi95": np.nan,
                "predicted_obsNt_sensitivity": p_lag,
                "selected_alpha": np.nan,
                "overdispersion_phi": np.nan,
            })
        obs_ca, pred_ca = np.asarray(obs_c), np.asarray(pred_c)
        metric_rows.append({
            "model": "Naive_LagCount_Persistence",
            "horizon_weeks": h,
            "n_weeks": len(obs_ca),
            "obs_total": int(obs_ca.sum()),
            "pred_total": round(float(pred_ca.sum()), 1),
            "RMSE": round(float(np.sqrt(np.mean((pred_ca - obs_ca) ** 2))), 3),
            "MAE": round(float(np.mean(np.abs(pred_ca - obs_ca))), 3),
            "Pearson_r": round(float(np.corrcoef(pred_ca, obs_ca)[0, 1]), 4),
            "Spearman_rho": round(float(stats.spearmanr(pred_ca, obs_ca).statistic), 4),
            "PI95_coverage": np.nan,
            "RMSE_obsNt_sensitivity": round(float(np.sqrt(np.mean((pred_ca - obs_ca) ** 2))), 3),
        })

        # 1b. Effort-normalized rate persistence with causal trailing 8-week median denominator: r_{t-h} * N_tilde_{t|t-h}
        obs_p, pred_p, pred_p_obsN = [], [], []
        for idx in eval_idx:
            orig = idx - h
            nt_c = causal_trailing_median_nt(n_all, orig, 8)
            p_cnt = float(rate_all[orig] * nt_c)
            p_obsN = float(rate_all[orig] * n_all[idx])
            obs_p.append(y_all[idx])
            pred_p.append(p_cnt)
            pred_p_obsN.append(p_obsN)
            pred_rows.append({
                "model": "Rate_Persistence_TrailingN",
                "horizon": h,
                "origin_iso_week": df.loc[orig, "iso_week_id"],
                "iso_week_id": df.loc[idx, "iso_week_id"],
                "week_start": df.loc[idx, "week_start"].strftime("%Y-%m-%d"),
                "causal_trailing8_Nt": round(nt_c, 2),
                "observed_Nt": int(n_all[idx]),
                "observed": int(y_all[idx]),
                "predicted": p_cnt,
                "lo95": np.nan,
                "hi95": np.nan,
                "predicted_obsNt_sensitivity": p_obsN,
                "selected_alpha": np.nan,
                "overdispersion_phi": np.nan,
            })
        obs_pa, pred_pa, pred_pa_obs = np.asarray(obs_p), np.asarray(pred_p), np.asarray(pred_p_obsN)
        metric_rows.append({
            "model": "Rate_Persistence_TrailingN",
            "horizon_weeks": h,
            "n_weeks": len(obs_pa),
            "obs_total": int(obs_pa.sum()),
            "pred_total": round(float(pred_pa.sum()), 1),
            "RMSE": round(float(np.sqrt(np.mean((pred_pa - obs_pa) ** 2))), 3),
            "MAE": round(float(np.mean(np.abs(pred_pa - obs_pa))), 3),
            "Pearson_r": round(float(np.corrcoef(pred_pa, obs_pa)[0, 1]), 4),
            "Spearman_rho": round(float(stats.spearmanr(pred_pa, obs_pa).statistic), 4),
            "PI95_coverage": np.nan,
            "RMSE_obsNt_sensitivity": round(float(np.sqrt(np.mean((pred_pa_obs - obs_pa) ** 2))), 3),
        })

        for mode in ("clinical", "weather", "wastewater", "full"):
            # For modes without weather, features do not depend on per-fold weather stats
            X_static = None
            if mode not in ("weather", "full"):
                X_static = build_dlnm_features(df, h, mode=mode)

            obs_l, pred_l, lo_l, hi_l, pred_obs_l = [], [], [], [], []
            for idx in eval_idx:
                orig = idx - h
                if mode in ("weather", "full"):
                    # Strictly causal weather standardization computed ONLY on weeks <= orig
                    t_slice = df.loc[:orig, "temp_mean"]
                    ah_slice = df.loc[:orig, "abs_humidity_gm3"]
                    t_stats = (float(t_slice.mean()), max(float(t_slice.std(ddof=1)), 1e-6))
                    ah_stats = (float(ah_slice.mean()), max(float(ah_slice.std(ddof=1)), 1e-6))
                    X_fold = build_dlnm_features(df.iloc[: idx + 1], h, mode=mode, temp_stats=t_stats, ah_stats=ah_stats)
                else:
                    X_fold = X_static

                valid_tr = [i for i in range(8, orig + 1) if not X_fold.iloc[i].isna().any() and n_all[i] > 0]
                if len(valid_tr) < 20:
                    continue

                pipe, best_alpha, phi = _fit_best_poisson(
                    X_fold.iloc[valid_tr].values, rate_all[valid_tr], n_all[valid_tr], y_all[valid_tr], alpha_grid
                )
                nt_c = causal_trailing_median_nt(n_all, orig, 8)
                rate_hat = float(np.clip(pipe.predict(X_fold.iloc[[idx]].values)[0], 0.0, 0.8))
                pred_cnt = rate_hat * nt_c
                pred_obsN = rate_hat * n_all[idx]

                # Strictly causal quasi-Poisson 95% PI using causal expected count pred_cnt (zero future Nt)
                sd_c = math.sqrt(max(pred_cnt, 0.2) * phi)
                lo = max(0.0, pred_cnt - 1.96 * sd_c)
                hi = pred_cnt + 1.96 * sd_c

                obs_l.append(y_all[idx])
                pred_l.append(pred_cnt)
                lo_l.append(lo)
                hi_l.append(hi)
                pred_obs_l.append(pred_obsN)
                pred_rows.append({
                    "model": f"Penalized_Poisson_DLNM_{mode}",
                    "horizon": h,
                    "origin_iso_week": df.loc[orig, "iso_week_id"],
                    "iso_week_id": df.loc[idx, "iso_week_id"],
                    "week_start": df.loc[idx, "week_start"].strftime("%Y-%m-%d"),
                    "causal_trailing8_Nt": round(nt_c, 2),
                    "observed_Nt": int(n_all[idx]),
                    "observed": int(y_all[idx]),
                    "predicted": pred_cnt,
                    "lo95": lo,
                    "hi95": hi,
                    "predicted_obsNt_sensitivity": pred_obsN,
                    "selected_alpha": best_alpha,
                    "overdispersion_phi": round(phi, 3),
                })

            obs_a, pred_a, lo_a, hi_a, po_a = map(np.asarray, (obs_l, pred_l, lo_l, hi_l, pred_obs_l))
            metric_rows.append({
                "model": f"Penalized_Poisson_DLNM_{mode}",
                "horizon_weeks": h,
                "n_weeks": len(obs_a),
                "obs_total": int(obs_a.sum()),
                "pred_total": round(float(pred_a.sum()), 1),
                "RMSE": round(float(np.sqrt(np.mean((pred_a - obs_a) ** 2))), 3),
                "MAE": round(float(np.mean(np.abs(pred_a - obs_a))), 3),
                "Pearson_r": round(float(np.corrcoef(pred_a, obs_a)[0, 1]), 4),
                "Spearman_rho": round(float(stats.spearmanr(pred_a, obs_a).statistic), 4),
                "PI95_coverage": round(float(np.mean((obs_a >= lo_a) & (obs_a <= hi_a))), 3),
                "RMSE_obsNt_sensitivity": round(float(np.sqrt(np.mean((po_a - obs_a) ** 2))), 3),
            })

            if mode == "full":
                last_dt = df["week_start"].iloc[-1]
                fut_dt = last_dt + pd.Timedelta(days=7 * h)
                fiso = fut_dt.isocalendar()
                fut_wk_id = f"{int(fiso.year)}-W{int(fiso.week):02d}"
                pad = pd.concat([df, pd.DataFrame([df.iloc[-1]] * h)], ignore_index=True)
                for step in range(1, h + 1):
                    dt_s = last_dt + pd.Timedelta(days=7 * step)
                    iw_s = int(dt_s.isocalendar().week)
                    pad.loc[len(df) - 1 + step, "sin1"] = math.sin(2.0 * math.pi * iw_s / 52.18)
                    pad.loc[len(df) - 1 + step, "cos1"] = math.cos(2.0 * math.pi * iw_s / 52.18)
                    pad.loc[len(df) - 1 + step, "sin2"] = math.sin(4.0 * math.pi * iw_s / 52.18)
                    pad.loc[len(df) - 1 + step, "cos2"] = math.cos(4.0 * math.pi * iw_s / 52.18)
                t_stats_live = (float(df["temp_mean"].mean()), max(float(df["temp_mean"].std(ddof=1)), 1e-6))
                ah_stats_live = (float(df["abs_humidity_gm3"].mean()), max(float(df["abs_humidity_gm3"].std(ddof=1)), 1e-6))
                X_pad = build_dlnm_features(pad, h, mode="full", temp_stats=t_stats_live, ah_stats=ah_stats_live)
                valid_all = [i for i in range(8, len(df)) if not X_pad.iloc[i].isna().any() and n_all[i] > 0]
                pipe_live, alpha_live, phi_live = _fit_best_poisson(
                    X_pad.iloc[valid_all].values, rate_all[valid_all], n_all[valid_all], y_all[valid_all], alpha_grid
                )
                expected_n = float(np.median(n_all[-8:]))
                p_rate = float(np.clip(pipe_live.predict(X_pad.iloc[[len(df) - 1 + h]].values)[0], 0.0, 0.8))
                p_cnt = p_rate * expected_n
                sd = math.sqrt(max(p_cnt, 0.2) * phi_live)
                live_rows.append({
                    "model": "Penalized_Poisson_DLNM_full",
                    "horizon_weeks": h,
                    "target_iso_week": fut_wk_id,
                    "target_week_start": fut_dt.strftime("%Y-%m-%d"),
                    "assumed_tested_N": round(expected_n, 1),
                    "predicted_positivity_pct": round(p_rate * 100, 2),
                    "predicted_cases": round(p_cnt, 2),
                    "lo95": round(max(0.0, p_cnt - 1.96 * sd), 2),
                    "hi95": round(p_cnt + 1.96 * sd, 2),
                    "selected_alpha": alpha_live,
                })

    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows), pd.DataFrame(live_rows)
