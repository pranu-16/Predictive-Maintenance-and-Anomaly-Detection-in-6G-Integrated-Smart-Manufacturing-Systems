"""
Thales Group — Predictive Maintenance AI Pipeline
Isolation Forest Anomaly Detection Engine
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

SENSOR_COLS = [
    "Temperature_C", "Vibration_Hz", "Power_Consumption_kW",
    "Network_Latency_ms", "Packet_Loss_%",
    "Quality_Control_Defect_Rate_%", "Error_Rate_%",
    "Production_Speed_units_per_hr", "Predictive_Maintenance_Score"
]

FEATURE_COLS = [
    "Temperature_C_dev", "Vibration_Hz_dev", "Power_Consumption_kW_dev",
    "Network_Latency_ms_dev", "Packet_Loss_%_dev",
    "Quality_Control_Defect_Rate_%_dev", "Error_Rate_%_dev",
    "vibration_power_ratio", "error_escalation", "maint_score_decay",
    "Predictive_Maintenance_Score"
]

def load_data(path):
    df = pd.read_csv(path)
    df["DateTime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Timestamp"].astype(str),
        dayfirst=True, errors="coerce"
    )
    return df.sort_values(["Machine_ID", "DateTime"]).reset_index(drop=True)

def engineer_features(df):
    grp = df.groupby("Machine_ID")
    for col in SENSOR_COLS:
        rm = grp[col].transform(lambda s: s.rolling(60, min_periods=5).mean())
        rs = grp[col].transform(lambda s: s.rolling(60, min_periods=5).std().fillna(1))
        df[f"{col}_dev"] = (df[col] - rm) / (rs + 1e-9)
    df["vibration_power_ratio"] = df["Vibration_Hz"] / (df["Power_Consumption_kW"] + 1e-3)
    df["error_escalation"] = grp["Error_Rate_%"].transform(
        lambda s: s.rolling(30, min_periods=5).mean().diff().fillna(0))
    df["maint_score_decay"] = grp["Predictive_Maintenance_Score"].transform(
        lambda s: s.rolling(30, min_periods=5).mean().diff().fillna(0))
    return df

def train_model(df):
    X = df[FEATURE_COLS].fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = IsolationForest(
        n_estimators=200, contamination=0.05,
        random_state=42, n_jobs=-1
    )
    model.fit(Xs)
    return model, scaler

def score_anomalies(df, model, scaler):
    Xs = scaler.transform(df[FEATURE_COLS].fillna(0))
    raw = model.score_samples(Xs)
    lo, hi = raw.min(), raw.max()
    df["anomaly_score"] = 1 - (raw - lo) / (hi - lo + 1e-9)
    df["maintenance_risk"] = pd.cut(
        df["anomaly_score"],
        bins=[0, 0.40, 0.70, 1.01],
        labels=["Low", "Medium", "High"]
    )
    return df

def compute_kpis(df):
    kpi = df.groupby("Machine_ID").agg(
        avg_score  = ("anomaly_score", "mean"),
        max_score  = ("anomaly_score", "max"),
        pct_high   = ("maintenance_risk", lambda x: (x == "High").mean() * 100),
        pct_med    = ("maintenance_risk", lambda x: (x == "Medium").mean() * 100),
        avg_err    = ("Error_Rate_%",    "mean"),
        avg_temp   = ("Temperature_C",   "mean"),
        avg_vib    = ("Vibration_Hz",    "mean"),
        avg_pwr    = ("Power_Consumption_kW", "mean"),
        avg_maint  = ("Predictive_Maintenance_Score", "mean"),
        total_recs = ("anomaly_score",   "count"),
    ).reset_index()
    kpi["risk"] = kpi.apply(
        lambda r: "High"   if r.pct_high >= 20 else
                  "Medium" if r.pct_med  >= 30 else "Low", axis=1)
    kpi["urgency"] = (
        kpi["avg_score"] * 0.5 +
        kpi["pct_high"] / 100 * 0.3 +
        kpi["avg_err"]  / 15  * 0.2
    ).round(4)
    return kpi.sort_values("avg_score", ascending=False).reset_index(drop=True)

def run_pipeline(path):
    df             = load_data(path)
    df             = engineer_features(df)
    model, scaler  = train_model(df)
    df             = score_anomalies(df, model, scaler)
    kpi            = compute_kpis(df)
    return df, kpi, model, scaler
