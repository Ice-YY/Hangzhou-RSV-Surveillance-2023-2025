"""Data loading, automatic RPM standardization, clinical covariates, and optional ERA5 weather auto-update."""
from pathlib import Path
import json
import urllib.request
import numpy as np
import pandas as pd


def parse_iso_week_start(iso_week_id: str) -> pd.Timestamp:
    y_str, w_str = iso_week_id.strip().split("-W")
    return pd.Timestamp.fromisocalendar(int(y_str), int(w_str), 1)


def fetch_missing_weather(weather_csv: Path, needed_weeks: list, cfg: dict) -> pd.DataFrame:
    existing = pd.read_csv(weather_csv) if weather_csv.exists() else pd.DataFrame()
    have = set(existing["iso_week_id"].astype(str)) if not existing.empty else set()
    missing = sorted(set(needed_weeks) - have)
    if not missing:
        return existing

    start_dt = min(parse_iso_week_start(w) for w in missing).strftime("%Y-%m-%d")
    end_dt = (max(parse_iso_week_start(w) for w in missing) + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    loc = cfg["location"]
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={loc['latitude']}&longitude={loc['longitude']}"
        f"&start_date={start_dt}&end_date={end_dt}"
        f"&daily=temperature_2m_mean,temperature_2m_min,relative_humidity_2m_mean,dew_point_2m_mean,precipitation_sum"
        f"&timezone={loc['timezone'].replace('/', '%2F')}"
    )
    raw = json.loads(urllib.request.urlopen(url, timeout=25).read().decode("utf-8"))["daily"]
    wdf = pd.DataFrame(raw)
    wdf["dt"] = pd.to_datetime(wdf["time"])
    iso = wdf["dt"].dt.isocalendar()
    wdf["iso_week_id"] = iso["year"].astype(int).astype(str) + "-W" + iso["week"].astype(int).astype(str).str.zfill(2)
    td = wdf["dew_point_2m_mean"].astype(float)
    tm = wdf["temperature_2m_mean"].astype(float)
    wdf["vapor_pressure_hpa"] = 6.1094 * np.exp((17.625 * td) / (td + 243.04))
    wdf["abs_humidity_gm3"] = 216.7 * wdf["vapor_pressure_hpa"] / (tm + 273.15)
    agg = wdf.groupby("iso_week_id", as_index=False).agg(
        temp_mean=("temperature_2m_mean", "mean"),
        temp_min=("temperature_2m_min", "min"),
        rh_mean=("relative_humidity_2m_mean", "mean"),
        vapor_pressure_hpa=("vapor_pressure_hpa", "mean"),
        abs_humidity_gm3=("abs_humidity_gm3", "mean"),
        precip_sum=("precipitation_sum", "sum"),
    )
    agg = agg[agg["iso_week_id"].isin(missing)]
    combined = pd.concat([existing, agg], ignore_index=True).drop_duplicates("iso_week_id", keep="last")
    combined = combined.sort_values("iso_week_id").reset_index(drop=True)
    combined.to_csv(weather_csv, index=False)
    return combined


def load_unified_dataset(data_dir: Path, cfg: dict, fetch_weather: bool = False) -> pd.DataFrame:
    """Merge clinical (including weekly inpatient fraction), RPM-standardized wastewater, and ERA5 weather."""
    clin = pd.read_csv(data_dir / "clinical" / "clinical_weekly_surveillance.csv")
    clin["iso_week_id"] = clin["iso_week_id"].astype(str).str.strip()
    if "week_start" not in clin.columns or clin["week_start"].isna().any():
        clin["week_start"] = clin["iso_week_id"].map(parse_iso_week_start)
    else:
        clin["week_start"] = pd.to_datetime(clin["week_start"])
    clin = clin.sort_values("week_start").reset_index(drop=True)

    for col in ("tested", "pos", "pos_A", "pos_B", "pos_AB", "inpatient_n"):
        if col not in clin.columns:
            clin[col] = 0
        clin[col] = pd.to_numeric(clin[col], errors="coerce").fillna(0).astype(int)
    clin["pos_rate"] = np.where(clin["tested"] > 0, clin["pos"] / clin["tested"], np.nan)
    if "inpatient_frac" not in clin.columns:
        clin["inpatient_frac"] = np.where(clin["tested"] > 0, clin["inpatient_n"] / clin["tested"], np.nan)
    else:
        clin["inpatient_frac"] = np.where(clin["tested"] > 0, pd.to_numeric(clin["inpatient_frac"], errors="coerce"), np.nan)

    iso = clin["week_start"].dt.isocalendar()
    clin["iso_year"] = iso["year"].astype(int)
    clin["iso_week"] = iso["week"].astype(int)

    ww = pd.read_csv(data_dir / "wastewater" / "wastewater_weekly_sequencing.csv")
    ww["iso_week_id"] = ww["iso_week_id"].astype(str).str.strip()
    ww["total_clean_reads"] = pd.to_numeric(ww["total_clean_reads"], errors="coerce")
    ww["rsv_a_reads"] = pd.to_numeric(ww["rsv_a_reads"], errors="coerce").fillna(0.0)
    ww["rsv_b_reads"] = pd.to_numeric(ww["rsv_b_reads"], errors="coerce").fillna(0.0)
    m_reads = ww["total_clean_reads"] / 1e6
    ww["rpm_A"] = np.where(m_reads > 0, ww["rsv_a_reads"] / m_reads, 0.0)
    ww["rpm_B"] = np.where(m_reads > 0, ww["rsv_b_reads"] / m_reads, 0.0)
    ww["rpm_total"] = ww["rpm_A"] + ww["rpm_B"]

    rpm_cfg = cfg["wastewater_rpm"]
    ww["detected_10x_rpm"] = (
        (ww["rpm_A"] >= rpm_cfg["ntc_10x_rpm_A"]) | (ww["rpm_B"] >= rpm_cfg["ntc_10x_rpm_B"])
    ).astype(int)
    ww["detected_100x_rpm"] = (
        (ww["rpm_A"] >= rpm_cfg["ntc_100x_rpm_A"]) | (ww["rpm_B"] >= rpm_cfg["ntc_100x_rpm_B"])
    ).astype(int)
    ww["ww_sampled"] = 1
    ww["ww_log_rpm_total"] = np.log10(ww["rpm_total"] + 1.0)
    ww["ww_log_rpm_A"] = np.log10(ww["rpm_A"] + 1.0)
    ww["ww_log_rpm_B"] = np.log10(ww["rpm_B"] + 1.0)
    for c in ("cov_10x_A", "cov_10x_B"):
        ww[c] = pd.to_numeric(ww[c], errors="coerce").fillna(0.0) if c in ww.columns else 0.0
    ww["cov_10x_max"] = np.maximum(ww["cov_10x_A"], ww["cov_10x_B"])
    ww["ww_tier"] = np.where(
        (ww["detected_10x_rpm"] == 1) & (ww["cov_10x_max"] >= 0.20), 2,
        np.where(ww["detected_10x_rpm"] == 1, 1, 0),
    ).astype(int)

    weather_csv = data_dir / "weather" / "hangzhou_era5_weather_weekly.csv"
    weather = fetch_missing_weather(weather_csv, clin["iso_week_id"].tolist(), cfg) if fetch_weather else pd.read_csv(weather_csv)
    weather["iso_week_id"] = weather["iso_week_id"].astype(str).str.strip()

    df = clin.merge(
        ww[["iso_week_id", "ww_sampled", "total_clean_reads", "rsv_a_reads", "rsv_b_reads",
            "rpm_A", "rpm_B", "rpm_total", "detected_10x_rpm", "detected_100x_rpm",
            "ww_log_rpm_total", "ww_log_rpm_A", "ww_log_rpm_B",
            "cov_10x_A", "cov_10x_B", "cov_10x_max", "ww_tier"]],
        on="iso_week_id", how="left",
    )
    df["ww_sampled"] = df["ww_sampled"].fillna(0).astype(int)
    for c in ("total_clean_reads", "rsv_a_reads", "rsv_b_reads", "rpm_A", "rpm_B", "rpm_total",
              "detected_10x_rpm", "detected_100x_rpm", "ww_log_rpm_total", "ww_log_rpm_A", "ww_log_rpm_B",
              "cov_10x_A", "cov_10x_B", "cov_10x_max"):
        df[c] = df[c].fillna(0.0)
    df["ww_tier"] = df["ww_tier"].fillna(0).astype(int)

    df = df.merge(weather, on="iso_week_id", how="left")
    for c in ("temp_mean", "abs_humidity_gm3", "precip_sum"):
        df[c] = df[c].ffill().bfill()

    df["sin1"] = np.sin(2.0 * np.pi * df["iso_week"] / 52.18)
    df["cos1"] = np.cos(2.0 * np.pi * df["iso_week"] / 52.18)
    df["sin2"] = np.sin(4.0 * np.pi * df["iso_week"] / 52.18)
    df["cos2"] = np.cos(4.0 * np.pi * df["iso_week"] / 52.18)
    return df
