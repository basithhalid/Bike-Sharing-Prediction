import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

ROOT_DIR = Path(__file__).resolve().parent.parent

MONTHS_MAP: dict[str, int] = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

WEEKDAYS_MAP: dict[str, int] = {
    "Sunday": 0,
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
}

WEATHER_MAP: dict[str, int] = {
    "Clear / Partly Cloudy": 1,
    "Mist / Overcast": 2,
    "Light Rain / Light Snow": 3,
    "Heavy Rain / Storm / Fog": 4,
}


def get_season_from_month(mnth: int) -> tuple[int, str]:
    """Derive season strictly from month per UCI quarterly calendar definition."""
    if mnth in (1, 2, 3):
        return 1, "Spring (Q1)"
    if mnth in (4, 5, 6):
        return 2, "Summer (Q2)"
    if mnth in (7, 8, 9):
        return 3, "Fall (Q3)"
    return 4, "Winter (Q4)"


def load_dataset_path() -> Path:
    for candidate in (ROOT_DIR / "hour_processed.csv", ROOT_DIR / "Results" / "hour_processed.csv"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find hour_processed.csv in workspace root or Results/.")


def train_model():
    """Load preprocessed data, perform chronological 80/20 split, and train regressor."""
    data_path = load_dataset_path()
    df = pd.read_csv(data_path)

    n_missing = int(df.isnull().sum().sum())
    if n_missing > 0:
        raise ValueError(f"Corrupt input file: {n_missing} unexpected NaNs found in {data_path}")

    X = df.drop(columns=["cnt"]).astype(float)
    y = df["cnt"].astype(float)

    # Strict chronological split preserves time order and prevents data leakage
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    if HAS_XGBOOST:
        engine_name = "XGBoost (Champion)"
        model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.20,
            max_depth=5,
            random_state=42,
            n_jobs=-1,
        )
    else:
        engine_name = "HistGradientBoosting (scikit-learn fallback)"
        model = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.10,
            max_depth=5,
            random_state=42,
        )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return {
        "model": model,
        "feature_columns": list(X.columns),
        "engine": engine_name,
        "r2": float(r2_score(y_test, preds)),
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "historical_mean": float(y.mean()),
        "total_records": int(len(df)),
    }


STATE = train_model()

app = FastAPI(title="Capital Bikeshare Demand API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    month: str = Field(default="October")
    dayOfWeek: str = Field(default="Monday")
    isHoliday: bool = Field(default=False)
    hour: int = Field(default=8, ge=0, le=23)
    tempC: float = Field(default=18.0, ge=0.0, le=41.0)
    humidityPct: float = Field(default=50.0, ge=0.0, le=100.0)
    windKmh: float = Field(default=12.0, ge=0.0, le=67.0)
    weather: str = Field(default="Clear / Partly Cloudy")


def build_feature_row(req: PredictRequest, hour_override: int | None = None) -> tuple[dict[str, float], dict[str, Any]]:
    """Construct exact feature vector matching hour_processed.csv columns."""
    hr = req.hour if hour_override is None else hour_override
    mnth = MONTHS_MAP.get(req.month, 10)
    weekday = WEEKDAYS_MAP.get(req.dayOfWeek, 1)
    season_code, season_label = get_season_from_month(mnth)
    w_code = WEATHER_MAP.get(req.weather, 1)
    holiday_val = 1 if req.isHoliday else 0

    is_weekend = 1 if weekday in (0, 6) else 0
    workingday = 1 if (is_weekend == 0 and holiday_val == 0) else 0

    norm_temp = req.tempC / 41.0
    norm_hum = req.humidityPct / 100.0
    norm_wind = req.windKmh / 67.0
    comfort_idx = norm_temp * (1.0 - norm_hum)
    is_rush_hour = 1.0 if hr in (7, 8, 9, 17, 18, 19) else 0.0

    feat = {
        "yr": 1.0,
        "mnth": float(mnth),
        "hr": float(hr),
        "holiday": float(holiday_val),
        "weekday": float(weekday),
        "workingday": float(workingday),
        "temp": float(norm_temp),
        "hum": float(norm_hum),
        "windspeed": float(norm_wind),
        "season_1": 1.0 if season_code == 1 else 0.0,
        "season_2": 1.0 if season_code == 2 else 0.0,
        "season_3": 1.0 if season_code == 3 else 0.0,
        "season_4": 1.0 if season_code == 4 else 0.0,
        "weather_1": 1.0 if w_code == 1 else 0.0,
        "weather_2": 1.0 if w_code == 2 else 0.0,
        "weather_3": 1.0 if w_code == 3 else 0.0,
        "weather_4": 1.0 if w_code == 4 else 0.0,
        "hr_sin": float(np.sin(2 * np.pi * hr / 24)),
        "hr_cos": float(np.cos(2 * np.pi * hr / 24)),
        "mnth_sin": float(np.sin(2 * np.pi * mnth / 12)),
        "mnth_cos": float(np.cos(2 * np.pi * mnth / 12)),
        "weekday_sin": float(np.sin(2 * np.pi * weekday / 7)),
        "weekday_cos": float(np.cos(2 * np.pi * weekday / 7)),
        "is_rush_hour": is_rush_hour,
        "is_weekend": float(is_weekend),
        "comfort_index": float(comfort_idx),
    }

    meta = {
        "seasonLabel": season_label,
        "workingday": bool(workingday),
        "isWeekend": bool(is_weekend),
        "isRushHour": bool(is_rush_hour),
        "comfortIndex": round(comfort_idx, 3),
        "normTemp": round(norm_temp, 3),
        "normHum": round(norm_hum, 3),
        "normWind": round(norm_wind, 3),
    }
    return feat, meta


def classify_demand(pred_count: int, req: PredictRequest, meta: dict[str, Any]) -> dict[str, str]:
    """Return operational status tier and dispatch directive."""
    if meta["isWeekend"]:
        day_context = f"Weekend ({req.dayOfWeek}) · Leisure & Recreational Ridership"
    elif req.isHoliday:
        day_context = f"Official Holiday ({req.dayOfWeek}) · Holiday Schedule Pattern"
    elif meta["isRushHour"]:
        day_context = f"Commute Rush Hour ({req.hour:02d}:00) · High Tidal Transit Flow"
    else:
        day_context = f"Weekday Standard ({req.hour:02d}:00) · Baseline Operational Flow"

    if pred_count > 380:
        return {
            "tier": "surge",
            "statusTitle": "CRITICAL COMMUTER SURGE",
            "statusDesc": "High Demand · Priority Dock Replenishment Required",
            "directiveTitle": "Priority Rebalancing Dispatch Activated",
            "directiveText": (
                f"Deploy motorized rebalancing trucks immediately to stage reserve bicycles at residential and "
                f"metro hubs prior to {req.hour:02d}:00. Evacuate return docks in major commercial districts to "
                f"prevent dock-lock and user turn-aways."
            ),
            "dayContext": day_context,
        }
    if pred_count > 140:
        return {
            "tier": "steady",
            "statusTitle": "STEADY OPERATIONAL TURNOVER",
            "statusDesc": "Standard Volume · Balanced Transit Corridors",
            "directiveTitle": "Standard Fleet Maintenance & Dock Leveling",
            "directiveText": (
                "Maintain station docks at approximately 50%–60% capacity. Monitor major arterial transfer "
                "stations along transit corridors to accommodate ongoing commuter throughput."
            ),
            "dayContext": day_context,
        }
    return {
        "tier": "offpeak",
        "statusTitle": "LOW OFF-PEAK WINDOW",
        "statusDesc": "Off-Peak · Fleet Capacity Available for Servicing",
        "directiveTitle": "Optimal Maintenance & Dock Servicing Window",
        "directiveText": (
            "Ideal operational window for preventative field maintenance, mobile battery replacements for "
            "e-bikes, dock diagnostic sweeps, and workshop repairs with zero service disruption."
        ),
        "dayContext": day_context,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "engine": STATE["engine"],
        "hasXgboost": HAS_XGBOOST,
        "r2": round(STATE["r2"], 4),
        "mae": round(STATE["mae"], 2),
        "rmse": round(STATE["rmse"], 2),
        "totalRecords": STATE["total_records"],
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    cols = STATE["feature_columns"]
    model = STATE["model"]

    # Predict 24-hour curve in one vectorized batch
    rows = []
    selected_meta: dict[str, Any] = {}
    for h in range(24):
        feat, meta = build_feature_row(req, hour_override=h)
        rows.append([feat[c] for c in cols])
        if h == req.hour:
            selected_meta = meta

    batch_df = pd.DataFrame(rows, columns=cols)
    batch_preds = [max(0, int(round(v))) for v in model.predict(batch_df)]
    pred_count = batch_preds[req.hour]

    advisory = classify_demand(pred_count, req, selected_meta)
    baseline_mean = int(round(STATE["historical_mean"]))

    return {
        "predictedCount": pred_count,
        "advisory": advisory,
        "metrics": {
            "r2": round(STATE["r2"], 4),
            "mae": round(STATE["mae"], 2),
            "rmse": round(STATE["rmse"], 2),
            "baselineDiff": pred_count - baseline_mean,
            "baselineMean": baseline_mean,
            "engine": STATE["engine"],
        },
        "features": selected_meta,
        "hourlyCurve": [
            {
                "hour": h,
                "label": f"{h:02d}:00",
                "count": batch_preds[h],
                "isCurrent": h == req.hour,
                "isRushHour": h in (7, 8, 9, 17, 18, 19),
            }
            for h in range(24)
        ],
    }


@app.get("/api/benchmarks")
def benchmarks() -> dict[str, Any]:
    metrics_dir = ROOT_DIR / "Results" / "models"
    items: list[dict[str, Any]] = []
    if metrics_dir.exists():
        for file_path in sorted(metrics_dir.glob("*_metrics.json")):
            with open(file_path, "r", encoding="utf-8") as f:
                items.append(json.load(f))
    items.sort(key=lambda x: x.get("R2_test", 0), reverse=True)
    return {"models": items}
