"""Deterministic reproduction of Tables 1, 2, 3, and S2 from de-identified aggregate stratum tables.

The clinical reproduction inputs omit direct patient identifiers, sample IDs, and exact ages.
Small cells and deterministic week cluster labels are retained for exact reproduction; the labels
can be aligned with the public weekly surveillance series. All binomial logistic regressions with
cluster-robust (Liang-Zeger) standard errors are computed directly from sufficient stratum counts.
"""
from __future__ import annotations

import sys
sys.modules["pyarrow"] = None

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PKG_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PKG_DIR / "data" / "clinical"
OUT_DIR = PKG_DIR / "results" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def fit_logit_cluster(y: np.ndarray, X: np.ndarray, groups: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    beta = np.zeros(p, dtype=float)
    for _ in range(60):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        grad = X.T @ (y - mu)
        step = np.linalg.solve(X.T @ (w[:, None] * X), grad)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(mu * (1.0 - mu), 1e-12)
    bread = np.linalg.inv(X.T @ (w[:, None] * X))
    if groups is None:
        cov = bread
    else:
        scores = X * (y - mu)[:, None]
        df_s = pd.DataFrame(scores)
        df_s["_g"] = np.asarray(groups)
        ug = df_s.groupby("_g", sort=False).sum().to_numpy()
        G = len(ug)
        scale = (G / (G - 1.0)) * ((n - 1.0) / (n - p))
        cov = scale * (bread @ (ug.T @ ug) @ bread)
    se = np.sqrt(np.diag(cov))
    pval = 2.0 * (1.0 - stats.norm.cdf(np.abs(beta / se)))
    return beta, se, pval


def bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    out = [0.0] * m
    prev = 1.0
    for rank_desc in range(m - 1, -1, -1):
        idx = int(order[rank_desc])
        prev = min(prev, pvals[idx] * m / (rank_desc + 1.0))
        out[idx] = prev
    return out


def make_design(df: pd.DataFrame, cols: list[str], ref_map: dict[str, str]) -> pd.DataFrame:
    parts = [pd.Series(1.0, index=df.index, name="Intercept")]
    for c in cols:
        if c in ref_map:
            ref = ref_map[c]
            for v in [x for x in sorted(df[c].unique()) if x != ref]:
                parts.append(pd.Series((df[c] == v).astype(float), index=df.index, name=f"{c}[{v}]"))
        else:
            parts.append(pd.Series(df[c].astype(float), index=df.index, name=c))
    return pd.concat(parts, axis=1)


def expand_binomial_strata(df: pd.DataFrame, n_col: str, k_col: str, keep_cols: list[str]) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        n = int(r[n_col])
        k = int(r[k_col])
        base = {c: r[c] for c in keep_cols}
        if k > 0:
            rows.extend([{**base, "_y": 1}] * k)
        if n - k > 0:
            rows.extend([{**base, "_y": 0}] * (n - k))
    return pd.DataFrame(rows)


def reproduce_table1() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(DATA_DIR / "clinical_strata_table1_counts.csv")
    rows = []

    def add_row(group_label: str, sub: pd.DataFrame):
        rec = {"characteristic": group_label}
        for yr in [2023, 2024, 2025]:
            sy = sub[sub["calendar_year"] == yr]
            k, n = int(sy["n_rsv_pos"].sum()), int(sy["n_tested"].sum())
            rec[f"y{yr}"] = f"{k}/{n:,} ({100.0*k/n:.2f}%)" if n > 0 else "0/0"
        kt, nt = int(sub["n_rsv_pos"].sum()), int(sub["n_tested"].sum())
        p, lo, hi = wilson_ci(kt, nt)
        rec["total"] = f"{kt}/{nt:,}"
        rec["total_pct_ci95"] = f"{p:.2f} ({lo:.2f}-{hi:.2f})"
        rows.append(rec)

    add_row("Overall RSV-positive", df)
    for s_val, lbl in [("Outpatient_ILI", "Outpatient (ILI)"), ("Inpatient_SARI", "Inpatient (SARI)")]:
        add_row(lbl, df[df["setting"] == s_val])
    for a_val in ["0-1", "2-5", "6-17", "18-59", "60-74", ">=75"]:
        add_row(f"Age {a_val} y", df[df["age6"] == a_val])
    for sx in ["Female", "Male"]:
        add_row(sx, df[df["sex"] == sx])
    for h_val, lbl in [
        ("Hangzhou_First_Peoples_Hospital", "Hangzhou First People's Hospital"),
        ("Childrens_Hospital_ZJU", "Children's Hospital, ZJU"),
    ]:
        add_row(lbl, df[df["hospital_site"] == h_val])

    # PCR subtype rows among RSV-positive
    for col, lbl in [
        ("n_pcr_A", "PCR subtype: RSV-A"),
        ("n_pcr_B", "PCR subtype: RSV-B"),
        ("n_pcr_AB", "PCR subtype: RSV-A/B co-detection"),
        ("n_pcr_untyped", "PCR subtype: Untyped"),
    ]:
        rec = {"characteristic": lbl}
        for yr in [2023, 2024, 2025]:
            sy = df[df["calendar_year"] == yr]
            c_yr = int(sy[col].sum())
            pos_yr = int(sy["n_rsv_pos"].sum())
            rec[f"y{yr}"] = f"{c_yr} ({100.0*c_yr/pos_yr:.1f}%)"
        ct = int(df[col].sum())
        pt = int(df["n_rsv_pos"].sum())
        rec["total"] = f"{ct} ({100.0*ct/pt:.1f}%)"
        rec["total_pct_ci95"] = "/"
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "table1_clinical_characteristics.csv", index=False)
    return out_df, {
        "total_tested": int(df["n_tested"].sum()),
        "total_rsv_pos": int(df["n_rsv_pos"].sum()),
        "overall_pct_wilson95": [round(x, 2) for x in wilson_ci(int(df["n_rsv_pos"].sum()), int(df["n_tested"].sum()))],
    }


def reproduce_table2_and_s2() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ep = pd.read_csv(DATA_DIR / "clinical_strata_epoch_counts.csv").set_index("wave_epoch")
    core = pd.read_csv(DATA_DIR / "clinical_strata_table2_core.csv")

    # Table S2 (6 age groups x 4 core waves)
    age_order = ["0-1", "2-5", "6-17", "18-59", "60-74", ">=75"]
    waves = ["Wave 1", "Wave 2", "Wave 3", "Wave 4"]
    s2_rows = []
    for a in age_order:
        rec = {"age_group": a}
        for w in waves:
            sub = core[(core["core_wave"] == w) & (core["age6"] == a)]
            k, n = int(sub["n_rsv_pos"].sum()), int(sub["n_tested"].sum())
            rec[w] = f"{k}/{n} ({100.0*k/n:.2f}%)"
        s2_rows.append(rec)
    s2_df = pd.DataFrame(s2_rows)
    s2_df.to_csv(OUT_DIR / "table_s2_age_by_wave_positivity.csv", index=False)

    # Direct standardization (6 age groups x 2 settings; reference = pooled 4-core windows)
    core_std = core[(core["age6"] != "Missing")].copy()
    strata_keys = sorted(core_std.groupby(["age6", "setting"]).groups.keys())
    w_ref = np.array(
        [core_std.loc[(core_std["age6"] == a) & (core_std["setting"] == s), "n_tested"].sum() for a, s in strata_keys],
        dtype=float,
    )
    w_ref /= w_ref.sum()

    rng = np.random.default_rng(42)
    B = 5000
    std_pt = {}
    boot_wk = {}
    boot_ind = {}
    for w in waves:
        cw = core_std[core_std["core_wave"] == w]
        ns = np.array([cw.loc[(cw["age6"] == a) & (cw["setting"] == s), "n_tested"].sum() for a, s in strata_keys], dtype=int)
        ks = np.array([cw.loc[(cw["age6"] == a) & (cw["setting"] == s), "n_rsv_pos"].sum() for a, s in strata_keys], dtype=int)
        ps = np.where(ns > 0, ks / np.maximum(ns, 1), 0.0)
        std_pt[w] = float((ps @ w_ref) * 100.0)

        # Individual-stratified bootstrap (binomial within wave x age x setting)
        draws = rng.binomial(ns[None, :], ps[None, :], size=(B, len(strata_keys)))
        rates_b = np.where(ns[None, :] > 0, draws / np.maximum(ns[None, :], 1), 0.0)
        boot_ind[w] = (rates_b @ w_ref) * 100.0

        # Primary ISO-week cluster bootstrap (resampling deterministic week clusters within each 17-week core wave)
        wks = sorted(cw["week_cluster_id"].unique())
        wk_n = np.zeros((len(wks), len(strata_keys)), dtype=float)
        wk_k = np.zeros((len(wks), len(strata_keys)), dtype=float)
        for wi, wk in enumerate(wks):
            sw = cw[cw["week_cluster_id"] == wk]
            for si, (a, s) in enumerate(strata_keys):
                cell = sw[(sw["age6"] == a) & (sw["setting"] == s)]
                wk_n[wi, si] = cell["n_tested"].sum()
                wk_k[wi, si] = cell["n_rsv_pos"].sum()
        idx = rng.integers(0, len(wks), size=(B, len(wks)))
        sum_n = wk_n[idx].sum(axis=1)
        sum_k = wk_k[idx].sum(axis=1)
        valid = sum_n > 0
        rates_w = np.where(valid, sum_k / np.maximum(sum_n, 1), 0.0)
        w_eff = np.where(valid, w_ref[None, :], 0.0)
        w_eff /= w_eff.sum(axis=1, keepdims=True)
        boot_wk[w] = (rates_w * w_eff).sum(axis=1) * 100.0

    # Adjusted core-window logistic regression (age6 + setting + sex + hospital_site, clustered by week_cluster_id)
    core_reg_strata = core[(core["age6"] != "Missing") & (core["sex"] != "Missing")].copy()
    exp_df = expand_binomial_strata(
        core_reg_strata,
        "n_tested",
        "n_rsv_pos",
        ["core_wave", "week_cluster_id", "age6", "setting", "sex", "hospital_site"],
    )
    Xdf = make_design(
        exp_df,
        ["core_wave", "age6", "setting", "sex", "hospital_site"],
        {
            "core_wave": "Wave 1",
            "age6": "0-1",
            "setting": "Outpatient_ILI",
            "sex": "Female",
            "hospital_site": "Hangzhou_First_Peoples_Hospital",
        },
    )
    b, se, p = fit_logit_cluster(exp_df["_y"].values, Xdf.values, exp_df["week_cluster_id"].values)
    names = list(Xdf.columns)
    wave_p_raw = [float(p[names.index(f"core_wave[{w}]")]) for w in ["Wave 2", "Wave 3", "Wave 4"]]
    wave_bh = bh_adjust(wave_p_raw)

    t2_rows = []
    for w in waves:
        ep_k, ep_n = int(ep.loc[w, "n_rsv_pos"]), int(ep.loc[w, "n_tested"])
        cw_all = core[core["core_wave"] == w]
        ck, cn = int(cw_all["n_rsv_pos"].sum()), int(cw_all["n_tested"].sum())
        cp, clo, chi = wilson_ci(ck, cn)
        wk_lo, wk_hi = [float(x) for x in np.percentile(boot_wk[w], [2.5, 97.5])]
        ind_lo, ind_hi = [float(x) for x in np.percentile(boot_ind[w], [2.5, 97.5])]
        if w == "Wave 1":
            or_str = "1.00 (Reference)"
            or_val, or_lo, or_hi, p_raw, p_bh = 1.0, 1.0, 1.0, float("nan"), float("nan")
        else:
            j = names.index(f"core_wave[{w}]")
            w_idx = ["Wave 2", "Wave 3", "Wave 4"].index(w)
            or_val = math.exp(float(b[j]))
            or_lo = math.exp(float(b[j] - 1.959963984540054 * se[j]))
            or_hi = math.exp(float(b[j] + 1.959963984540054 * se[j]))
            p_raw = wave_p_raw[w_idx]
            p_bh = wave_bh[w_idx]
            or_str = f"{or_val:.2f} ({or_lo:.2f}-{or_hi:.2f}; BH P = {p_bh:.3f})"
        t2_rows.append({
            "wave": w,
            "epoch_pos": ep_k,
            "epoch_tested": ep_n,
            "epoch_pct": round(100.0 * ep_k / ep_n, 2),
            "core_pos": ck,
            "core_tested": cn,
            "core_crude_pct": round(cp, 2),
            "core_crude_ci95_lo": round(clo, 2),
            "core_crude_ci95_hi": round(chi, 2),
            "core_std_pct": round(std_pt[w], 2),
            "core_std_week_boot95_lo": round(wk_lo, 2),
            "core_std_week_boot95_hi": round(wk_hi, 2),
            "core_std_ind_boot95_lo": round(ind_lo, 2),
            "core_std_ind_boot95_hi": round(ind_hi, 2),
            "core_aOR": round(or_val, 2),
            "core_aOR_ci95_lo": round(or_lo, 2),
            "core_aOR_ci95_hi": round(or_hi, 2),
            "core_p_raw": round(p_raw, 4) if not math.isnan(p_raw) else None,
            "core_p_bh": round(p_bh, 4) if not math.isnan(p_bh) else None,
            "core_aOR_label": or_str,
        })
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(OUT_DIR / "table2_core_waves_standardized.csv", index=False)

    diffs = {}
    for a, b_w in [("Wave 1", "Wave 2"), ("Wave 4", "Wave 1"), ("Wave 3", "Wave 1")]:
        dw = boot_wk[a] - boot_wk[b_w]
        di = boot_ind[a] - boot_ind[b_w]
        diffs[f"{a}_minus_{b_w}"] = {
            "point_diff_pp": round(std_pt[a] - std_pt[b_w], 2),
            "week_cluster_boot95_pp": [round(float(x), 2) for x in np.percentile(dw, [2.5, 97.5])],
            "indiv_strat_boot95_pp": [round(float(x), 2) for x in np.percentile(di, [2.5, 97.5])],
        }

    # Sensitivity: Direct standardization including hospital_site (age6 x setting x hospital_site; pooled 4-core weights; renormalized over non-empty wave cells)
    h_keys = sorted(core_std.groupby(["age6", "setting", "hospital_site"]).groups.keys())
    wh_ref = np.array(
        [core_std.loc[(core_std["age6"] == a) & (core_std["setting"] == s) & (core_std["hospital_site"] == h), "n_tested"].sum() for a, s, h in h_keys],
        dtype=float,
    )
    wh_ref /= wh_ref.sum()
    rng_h = np.random.default_rng(42)
    h_rows = []
    for w in waves:
        cw = core_std[core_std["core_wave"] == w]
        ns = np.array([cw.loc[(cw["age6"] == a) & (cw["setting"] == s) & (cw["hospital_site"] == h), "n_tested"].sum() for a, s, h in h_keys], dtype=float)
        ks = np.array([cw.loc[(cw["age6"] == a) & (cw["setting"] == s) & (cw["hospital_site"] == h), "n_rsv_pos"].sum() for a, s, h in h_keys], dtype=float)
        val = ns > 0
        ps = np.where(val, ks / np.maximum(ns, 1.0), 0.0)
        we = np.where(val, wh_ref, 0.0)
        we /= we.sum()
        pt_h = float((ps @ we) * 100.0)

        wks = sorted(cw["week_cluster_id"].unique())
        wk_n = np.zeros((len(wks), len(h_keys)), dtype=float)
        wk_k = np.zeros((len(wks), len(h_keys)), dtype=float)
        for wi, wk in enumerate(wks):
            sw = cw[cw["week_cluster_id"] == wk]
            for si, (a, s, h) in enumerate(h_keys):
                cell = sw[(sw["age6"] == a) & (sw["setting"] == s) & (sw["hospital_site"] == h)]
                wk_n[wi, si] = cell["n_tested"].sum()
                wk_k[wi, si] = cell["n_rsv_pos"].sum()
        idx_h = rng_h.integers(0, len(wks), size=(B, len(wks)))
        sn = wk_n[idx_h].sum(axis=1)
        sk = wk_k[idx_h].sum(axis=1)
        vh = sn > 0
        rw = np.where(vh, sk / np.maximum(sn, 1.0), 0.0)
        we_b = np.where(vh, wh_ref[None, :], 0.0)
        we_b /= we_b.sum(axis=1, keepdims=True)
        bh_dist = (rw * we_b).sum(axis=1) * 100.0
        lo_h, hi_h = [float(x) for x in np.percentile(bh_dist, [2.5, 97.5])]
        h_rows.append({
            "wave": w,
            "age_setting_std_pct": round(std_pt[w], 2),
            "age_setting_hospital_std_pct": round(pt_h, 2),
            "hospital_std_week_boot95_lo": round(lo_h, 2),
            "hospital_std_week_boot95_hi": round(hi_h, 2),
            "nonempty_strata": f"{int(val.sum())}/{len(h_keys)}",
        })
    h_df = pd.DataFrame(h_rows)
    h_df.to_csv(OUT_DIR / "table2_hospital_standardized_sensitivity.csv", index=False)

    return t2_df, s2_df, {
        "core_logit_n": int(len(exp_df)),
        "core_logit_clusters": int(exp_df["week_cluster_id"].nunique()),
        "standardized_rate_diffs": diffs,
        "hospital_standardized_sensitivity": h_rows,
    }


def reproduce_table3() -> tuple[pd.DataFrame, dict]:
    st = pd.read_csv(DATA_DIR / "clinical_strata_table3_codetection.csv")
    vr = pd.read_csv(DATA_DIR / "clinical_strata_table3_viruses.csv")

    rows = []
    tot_all = int(st["n_rsv_pos"].sum())
    tot_ili = int(st.loc[st["setting"] == "Outpatient_ILI", "n_rsv_pos"].sum())
    tot_sari = int(st.loc[st["setting"] == "Inpatient_SARI", "n_rsv_pos"].sum())
    co_all = int(st.loc[st["viral_codetection"] == 1, "n_rsv_pos"].sum())
    co_ili = int(st.loc[(st["setting"] == "Outpatient_ILI") & (st["viral_codetection"] == 1), "n_rsv_pos"].sum())
    co_sari = int(st.loc[(st["setting"] == "Inpatient_SARI") & (st["viral_codetection"] == 1), "n_rsv_pos"].sum())

    # Crude OR (inpatient vs outpatient given viral co-detection)
    a = co_sari
    b_c = tot_sari - co_sari
    c = co_ili
    d = tot_ili - co_ili
    crude_or = (a * d) / (b_c * c)
    se_crude = math.sqrt(1 / a + 1 / b_c + 1 / c + 1 / d)
    crude_ci = (math.exp(math.log(crude_or) - 1.959963984540054 * se_crude),
                math.exp(math.log(crude_or) + 1.959963984540054 * se_crude))

    # Adjusted inpatient logistic regression (clustered by deterministic week_cluster_id)
    exp_rows = []
    for _, r in st.iterrows():
        n = int(r["n_rsv_pos"])
        rec = {
            "inpatient": 1 if r["setting"] == "Inpatient_SARI" else 0,
            "viral_codetection": int(r["viral_codetection"]),
            "age6": r["age6"],
            "sex": r["sex"],
            "wave_epoch": r["wave_epoch"],
            "hospital_site": r["hospital_site"],
            "week_cluster_id": r["week_cluster_id"],
        }
        exp_rows.extend([rec] * n)
    pos_df = pd.DataFrame(exp_rows)
    X3 = make_design(
        pos_df,
        ["viral_codetection", "age6", "sex", "wave_epoch", "hospital_site"],
        {
            "age6": "0-1",
            "sex": "Female",
            "wave_epoch": "Wave 1",
            "hospital_site": "Hangzhou_First_Peoples_Hospital",
        },
    )
    b3, se3, p3 = fit_logit_cluster(pos_df["inpatient"].values, X3.values, pos_df["week_cluster_id"].values)
    j3 = list(X3.columns).index("viral_codetection")
    aor = math.exp(float(b3[j3]))
    aor_lo = math.exp(float(b3[j3] - 1.959963984540054 * se3[j3]))
    aor_hi = math.exp(float(b3[j3] + 1.959963984540054 * se3[j3]))
    aor_p = float(p3[j3])

    rows.append({
        "category": "Any viral co-detection (>=1 virus)",
        "all_rsv_pos": f"{co_all}/{tot_all} ({100.0*co_all/tot_all:.1f}%)",
        "outpatient_ili": f"{co_ili}/{tot_ili} ({100.0*co_ili/tot_ili:.1f}%)",
        "inpatient_sari": f"{co_sari}/{tot_sari} ({100.0*co_sari/tot_sari:.1f}%)",
        "adjusted_inpatient_or": f"{aor:.2f} ({aor_lo:.2f}-{aor_hi:.2f}; P = {aor_p:.2e})",
    })

    for w in ["Wave 1", "Wave 2", "Wave 3", "Wave 4"]:
        sw = st[st["core_wave"] == w]
        wa, wai, was = int(sw["n_rsv_pos"].sum()), int(sw.loc[sw["setting"] == "Outpatient_ILI", "n_rsv_pos"].sum()), int(sw.loc[sw["setting"] == "Inpatient_SARI", "n_rsv_pos"].sum())
        ca, cai, cas = (
            int(sw.loc[sw["viral_codetection"] == 1, "n_rsv_pos"].sum()),
            int(sw.loc[(sw["setting"] == "Outpatient_ILI") & (sw["viral_codetection"] == 1), "n_rsv_pos"].sum()),
            int(sw.loc[(sw["setting"] == "Inpatient_SARI") & (sw["viral_codetection"] == 1), "n_rsv_pos"].sum()),
        )
        rows.append({
            "category": f"{w} core",
            "all_rsv_pos": f"{ca}/{wa} ({100.0*ca/wa:.1f}%)",
            "outpatient_ili": f"{cai}/{wai} ({100.0*cai/wai:.1f}%)",
            "inpatient_sari": f"{cas}/{was} ({100.0*cas/was:.1f}%)",
            "adjusted_inpatient_or": "-",
        })

    for _, r in vr.iterrows():
        rows.append({
            "category": r["virus"],
            "all_rsv_pos": f"{int(r['all_rsv_pos'])} ({100.0*int(r['all_rsv_pos'])/tot_all:.1f}%)",
            "outpatient_ili": f"{int(r['outpatient_ili'])} ({100.0*int(r['outpatient_ili'])/tot_ili:.1f}%)",
            "inpatient_sari": f"{int(r['inpatient_sari'])} ({100.0*int(r['inpatient_sari'])/tot_sari:.1f}%)",
            "adjusted_inpatient_or": "-",
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "table3_viral_codetection.csv", index=False)
    return out_df, {
        "n_rsv_pos": tot_all,
        "clusters": int(pos_df["week_cluster_id"].nunique()),
        "crude_or": round(crude_or, 2),
        "crude_ci95": [round(crude_ci[0], 2), round(crude_ci[1], 2)],
        "adjusted_inpatient_or": round(aor, 2),
        "adjusted_inpatient_ci95": [round(aor_lo, 2), round(aor_hi, 2)],
        "adjusted_inpatient_p": aor_p,
    }


def main():
    t1_df, s1 = reproduce_table1()
    t2_df, s2_df, s2 = reproduce_table2_and_s2()
    t3_df, s3 = reproduce_table3()

    summary = {"table1": s1, "table2": s2, "table3": s3}
    (OUT_DIR / "clinical_tables_1_to_3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== TABLE 1 REPRODUCED (DE-IDENTIFIED STRATA) ===")
    print(t1_df.to_string(index=False))
    print("\n=== TABLE 2 CORE DIRECT STANDARDIZATION + BOOTSTRAP 95% CIs + ADJUSTED LOGIT ===")
    print(t2_df[["wave", "epoch_pos", "epoch_tested", "core_crude_pct", "core_std_pct", "core_std_week_boot95_lo", "core_std_week_boot95_hi", "core_aOR_label"]].to_string(index=False))
    print("\nStandardized rate differences (pp):", json.dumps(s2["standardized_rate_diffs"], indent=2))
    print("\n=== TABLE 3 VIRAL CO-DETECTION + ADJUSTED INPATIENT LOGIT ===")
    print(t3_df.head(6).to_string(index=False))
    print("\n=== TABLE S2 AGE x WAVE CORE POSITIVITY ===")
    print(s2_df.to_string(index=False))


if __name__ == "__main__":
    main()
