"""Generate the 4-panel Figure S2 preview directly from reproducible pipeline outputs."""
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec


def _to_dt(s):
    return dt.datetime.strptime(str(s)[:10], "%Y-%m-%d")


def make_figure_s2(
    rt_post: pd.DataFrame,
    sub_rt: pd.DataFrame,
    all_preds: pd.DataFrame,
    combined_metrics: pd.DataFrame,
    out_dir: Path,
):
    """Render the 4-panel Figure S2 preview (Panels A-D) from 03_reproduce_wastewater_and_forecast.py outputs."""
    m104 = combined_metrics[combined_metrics["window"] == "Waves_2_4_104w"]
    mw4 = combined_metrics[combined_metrics["window"] == "Wave_4_22w"]

    def get_m(df_m, model, h, col):
        return float(df_m[(df_m["model"] == model) & (df_m["horizon_weeks"] == h)][col].iloc[0])

    r_overall = float(np.corrcoef(rt_post["Rt_dual_rpm_med"], rt_post["Rt_clin_med"])[0, 1])
    r_sub_a = float(np.corrcoef(sub_rt["Rt_A_med"], sub_rt["Rt_A_clin_med"])[0, 1])
    r_sub_b = float(np.corrcoef(sub_rt["Rt_B_med"], sub_rt["Rt_B_clin_med"])[0, 1])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 9.9,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })
    fig = plt.figure(figsize=(12.6, 11.2), dpi=300)
    gs = GridSpec(3, 2, height_ratios=[1.0, 1.04, 1.14], hspace=0.45, wspace=0.24, left=0.07, right=0.93, top=0.95, bottom=0.06)

    # Panel A: Overall Bayesian Rt (Calibrated on 2023 Pre-Evaluation Weeks)
    axA = fig.add_subplot(gs[0, :])
    datesA = [_to_dt(s) for s in rt_post["week_start"]]
    axA.bar(datesA, rt_post["pos"].values, width=5.2, color="#B8C4D8", alpha=0.65, label="Weekly clinical RSV positives")
    axA.set_ylabel("Weekly RSV positives", color="#3A4A5E")
    axA.set_ylim(0, 19)
    axA.set_xlim(dt.datetime(2022, 12, 15), dt.datetime(2026, 1, 15))
    axA.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    axA.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axA2 = axA.twinx()
    axA2.spines["top"].set_visible(False)
    axA2.fill_between(datesA, rt_post["Rt_dual_rpm_lo95"].values, rt_post["Rt_dual_rpm_hi95"].values, color="#3B73E6", alpha=0.16, linewidth=0)
    axA2.plot(datesA, rt_post["Rt_dual_rpm_med"].values, color="#1D56D0", lw=1.9, label=r"Dual-channel $R_t$ (latent-calibrated WW)")
    axA2.plot(datesA, rt_post["Rt_clin_med"].values, color="#475569", lw=1.3, ls=":", label=rf"Clinical-only $R_t$ (ablation; $r = {r_overall:.4f}$)")
    axA2.axhline(1.0, color="#C9332B", lw=1.1, ls="--", label=r"$R_t = 1.0$")
    axA2.set_ylabel(r"Effective reproduction number ($R_t$)", color="#1D56D0")
    axA2.set_ylim(0.25, 2.45)
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=8.2, columnspacing=0.9)
    axA.set_title(r"A. Overall Bayesian State-Space $R_t$ (Calibrated on 2023-W01–W48 Pre-Origin Weeks): Dual-Channel vs. Clinical-Only", loc="left", pad=12)

    # Panel B: Exploratory Retrospective Subtype-Specific Rt (Full 113-Week Calibration)
    axB = fig.add_subplot(gs[1, :])
    datesB = [_to_dt(s) for s in sub_rt["week_start"]]
    # ISO-week aligned shading: W29 (Mon 2025-07-14) to W34 (Sun 2025-08-24) & W38 (Mon 2025-09-15) to W42 (Sun 2025-10-19)
    axB.axvspan(dt.datetime(2025, 7, 14), dt.datetime(2025, 8, 24), color="#E63946", alpha=0.09)
    axB.axvspan(dt.datetime(2025, 9, 15), dt.datetime(2025, 10, 19), color="#F4A261", alpha=0.16)
    axB.fill_between(datesB, sub_rt["Rt_A_lo95"].values, sub_rt["Rt_A_hi95"].values, color="#C92A2A", alpha=0.12, linewidth=0)
    axB.fill_between(datesB, sub_rt["Rt_B_lo95"].values, sub_rt["Rt_B_hi95"].values, color="#0E7C7B", alpha=0.12, linewidth=0)
    axB.plot(datesB, sub_rt["Rt_A_med"].values, color="#B81D24", lw=1.8, label=r"RSV-A dual $R_t$ (PCR-A + WW)")
    axB.plot(datesB, sub_rt["Rt_A_clin_med"].values, color="#B81D24", lw=1.1, ls=":", alpha=0.85, label=rf"RSV-A clinical-only ($r = {r_sub_a:.3f}$)")
    axB.plot(datesB, sub_rt["Rt_B_med"].values, color="#0B6E6E", lw=1.8, label=r"RSV-B dual $R_t$ (PCR-B + WW)")
    axB.plot(datesB, sub_rt["Rt_B_clin_med"].values, color="#0B6E6E", lw=1.1, ls=":", alpha=0.85, label=rf"RSV-B clinical-only ($r = {r_sub_b:.3f}$)")
    axB.axhline(1.0, color="#333333", lw=1.0, ls="--")
    axB.set_ylim(0.25, 2.45)
    axB.set_xlim(dt.datetime(2023, 10, 15), dt.datetime(2026, 1, 15))
    axB.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axB.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axB.set_ylabel(r"Subtype-specific $R_t$")
    axB.legend(loc="upper left", ncol=2, fontsize=8.0, columnspacing=1.0)
    axB.text(dt.datetime(2025, 7, 8), 1.94, "W29–W34 (Jul 14–Aug 24):\nRSV-A point est. 1.02–1.31\n(95% CrI spans 1)", color="#9E1B24", fontsize=7.2, ha="right", fontweight="bold")
    axB.text(dt.datetime(2025, 10, 24), 1.94, "W38–W42 (Sep 15–Oct 19):\nA+B point est. >1\n(95% CrI spans 1)", color="#9A5B13", fontsize=7.2, ha="left", fontweight="bold")
    axB.set_title(r"B. Exploratory Retrospective Subtype-Specific $R_t$ (Full 113-Week Calibration, 2023-W44 to 2025-W52)", loc="left", pad=8)

    # Panel C: Wave 4 Evaluation Window (22w): Strictly Causal 1-Week Clinical Components, Ensemble & Dual-Rt Contrast
    axC = fig.add_subplot(gs[2, 0])
    w4_sub = all_preds[(all_preds["horizon"] == 1) & (all_preds["iso_week_id"] >= "2025-W31")]
    w4_dc = w4_sub[w4_sub["model"] == "Penalized_Poisson_DLNM_clinical"]
    w4_rc = w4_sub[w4_sub["model"] == "Rt_ClinicalOnly_Median"]
    w4_nv = w4_sub[w4_sub["model"] == "Naive_LagCount_Persistence"]
    w4_rd = w4_sub[w4_sub["model"] == "Rt_Dual_RPM_Median"]
    w4_en = w4_sub[w4_sub["model"] == "Ensemble_50_50_Clinical"]
    datesC = [_to_dt(s) for s in w4_dc["week_start"]]

    cov_en = get_m(mw4, "Ensemble_50_50_Clinical", 1, "PI95_coverage") * 100
    axC.fill_between(datesC, w4_en["lo95"].values, w4_en["hi95"].values, color="#15803D", alpha=0.13, linewidth=0, label=f"50/50 Ens. (Clin) bounds ({cov_en:.0f}% cov.)")
    axC.plot(datesC, w4_dc["observed"].values, color="#111111", lw=1.8, marker="o", ms=3.4, label="Observed (n = 161)")
    axC.plot(datesC, w4_nv["predicted"].values, color="#64748B", lw=1.2, ls=":", label=rf"Lag-count naive $y_{{t-1}}$ ({get_m(mw4,'Naive_LagCount_Persistence',1,'pred_total'):.1f}; RMSE {get_m(mw4,'Naive_LagCount_Persistence',1,'RMSE'):.2f})")
    axC.plot(datesC, w4_dc["predicted"].values, color="#D97706", lw=1.5, label=f"DLNM Clin 1w ({get_m(mw4,'Penalized_Poisson_DLNM_clinical',1,'pred_total'):.1f}; RMSE {get_m(mw4,'Penalized_Poisson_DLNM_clinical',1,'RMSE'):.2f})")
    axC.plot(datesC, w4_rc["predicted"].values, color="#2563EB", lw=1.4, ls="--", label=rf"Damped Clin $R_t$ 1w ({get_m(mw4,'Rt_ClinicalOnly_Median',1,'pred_total'):.1f}; RMSE {get_m(mw4,'Rt_ClinicalOnly_Median',1,'RMSE'):.2f})")
    axC.plot(datesC, w4_rd["predicted"].values, color="#9333EA", lw=1.3, ls="-.", label=rf"Damped Dual $R_t$ 1w (WW) ({get_m(mw4,'Rt_Dual_RPM_Median',1,'pred_total'):.1f}; RMSE {get_m(mw4,'Rt_Dual_RPM_Median',1,'RMSE'):.2f})")
    axC.plot(datesC, w4_en["predicted"].values, color="#15803D", lw=2.0, label=f"Fixed 50/50 Ens. (Clin) ({get_m(mw4,'Ensemble_50_50_Clinical',1,'pred_total'):.1f}; RMSE {get_m(mw4,'Ensemble_50_50_Clinical',1,'RMSE'):.2f})")
    axC.set_ylim(0, 27)
    axC.set_ylabel("Weekly RSV-positive cases")
    axC.xaxis.set_major_locator(mdates.WeekdayLocator(interval=4))
    axC.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    plt.setp(axC.get_xticklabels(), rotation=25, ha="right")
    axC.legend(loc="upper right", fontsize=6.4)
    axC.set_title("C. Wave 4 Evaluation Window (22w): Strictly Causal 1-Week Models", loc="left", pad=8)

    # Panel D: 104-Week Strictly Causal RMSE Comparison (Waves 2-4, n = 350)
    axD = fig.add_subplot(gs[2, 1])
    models8 = [
        ("Naive_LagCount_Persistence", r"Lag-count naive ($y_{t-h}$)", "#64748B"),
        ("Rate_Persistence_TrailingN", "Rate persist. (trailing N)", "#94A3B8"),
        ("Penalized_Poisson_DLNM_clinical", "DLNM clinical", "#CBD5E1"),
        ("Penalized_Poisson_DLNM_wastewater", "DLNM clin+WW", "#F59E0B"),
        ("Rt_ClinicalOnly_Median", r"Damped $R_t$ clin", "#60A5FA"),
        ("Rt_Dual_RPM_Median", r"Damped $R_t$ dual", "#1D4ED8"),
        ("Ensemble_50_50_Clinical", "Fixed 50/50 (Clin)", "#15803D"),
        ("Ensemble_50_50_Wastewater", "Fixed 50/50 (WW)", "#86EFAC"),
    ]
    x = np.arange(3)
    width = 0.102
    for i, (mkey, lbl, col) in enumerate(models8):
        vals = [get_m(m104, mkey, h, "RMSE") for h in (1, 2, 4)]
        offset = (i - 3.5) * width
        bars = axD.bar(x + offset, vals, width=width * 0.90, color=col, edgecolor="#334155", linewidth=0.42, label=lbl)
        for b in bars:
            hv = b.get_height()
            axD.text(b.get_x() + b.get_width() / 2.0, hv + 0.06, f"{hv:.2f}", ha="center", va="bottom", fontsize=5.5, color="#1E293B", rotation=90)
    axD.set_xticks(x)
    axD.set_xticklabels(["1-week ahead", "2-week ahead", "4-week ahead"])
    axD.set_ylim(0, 5.1)
    axD.set_ylabel("Out-of-sample RMSE (cases/week)")
    axD.legend(loc="upper left", ncol=2, fontsize=6.5, columnspacing=0.6)
    axD.set_title("D. 104-Week Strictly Causal RMSE Comparison (Waves 2–4, n = 350)", loc="left", pad=8)

    fig.savefig(out_dir / "figure_s2_rt_and_forecasting.pdf")
    fig.savefig(out_dir / "figure_s2_rt_and_forecasting.png", dpi=300)
    plt.close(fig)
