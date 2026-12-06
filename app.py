import os
import sys
import numpy as np
import pandas as pd
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

print("Loading dataset and initializing Champion XGBoost model...")

# -----------------------------------------------------------------------------
# 1. LOAD PREPROCESSED DATA & TRAIN CHAMPION XGBOOST MODEL
# -----------------------------------------------------------------------------
path = "hour_processed.csv"
if not os.path.exists(path):
    if os.path.exists("Results/hour_processed.csv"):
        path = "Results/hour_processed.csv"
    else:
        raise FileNotFoundError(f"Could not find '{path}'. Ensure hour_processed.csv is in the workspace.")

df = pd.read_csv(path)

n_missing = df.isnull().sum().sum()
if n_missing > 0:
    raise ValueError(f"Corrupt input file: {n_missing} unexpected NaNs found in {path}")

# Separate features and target
X = df.drop(columns=['cnt']).astype(float)
y = df['cnt'].astype(float)

# 80/20 Chronological Split (Strictly preserves time order, prevents leakage)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Train Tuned Champion Configuration: lr=0.20, max_depth=5, n_estimators=200
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.20,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Calculate test accuracy benchmarks
preds = model.predict(X_test)
test_r2 = r2_score(y_test, preds)
test_mae = mean_absolute_error(y_test, preds)
test_rmse = np.sqrt(mean_squared_error(y_test, preds))

print(f"Model ready! Test R²: {test_r2:.4f} | Test MAE: {test_mae:.2f} bikes | Test RMSE: {test_rmse:.2f} bikes")

# -----------------------------------------------------------------------------
# 2. CALENDAR & METEOROLOGICAL MAPPINGS
# -----------------------------------------------------------------------------
MONTHS_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}

WEEKDAYS_MAP = {
    "Monday": 1, "Tuesday": 2, "Wednesday": 3,
    "Thursday": 4, "Friday": 5, "Saturday": 6, "Sunday": 0
}

WEATHER_MAP = {
    "Clear / Partly Cloudy": 1,
    "Mist / Overcast": 2,
    "Light Rain / Light Snow": 3,
    "Heavy Rain / Storm / Fog": 4
}

def get_season_from_month(mnth):
    """
    Derives season strictly from month per UCI quarterly calendar definition:
    1: Spring (Jan-Mar), 2: Summer (Apr-Jun), 3: Fall (Jul-Sep), 4: Winter (Oct-Dec)
    Eliminates inconsistent edge cases like 'January + Summer'.
    """
    if mnth in [1, 2, 3]:
        return 1, "Spring (Q1)"
    elif mnth in [4, 5, 6]:
        return 2, "Summer (Q2)"
    elif mnth in [7, 8, 9]:
        return 3, "Fall (Q3)"
    else:
        return 4, "Winter (Q4)"

# -----------------------------------------------------------------------------
# 3. PREDICTION ENGINE & DOMAIN ADVISORY LOGIC
# -----------------------------------------------------------------------------
def predict_demand(month_str, day_of_week_str, is_holiday, hour, temp_c, humidity_pct, wind_kmh, weather_str):
    mnth = MONTHS_MAP[month_str]
    weekday = WEEKDAYS_MAP[day_of_week_str]
    season_code, season_label = get_season_from_month(mnth)
    w_code = WEATHER_MAP[weather_str]
    holiday_val = 1 if is_holiday else 0

    # Calendar logic
    is_weekend = 1 if weekday in [0, 6] else 0
    workingday = 1 if (is_weekend == 0 and holiday_val == 0) else 0

    # Normalization per UCI definitions
    norm_temp = temp_c / 41.0
    norm_hum = humidity_pct / 100.0
    norm_wind = wind_kmh / 67.0
    comfort_idx = norm_temp * (1.0 - norm_hum)

    # Reconstruct exact feature vector
    feat = {
        'yr': 1.0,
        'mnth': float(mnth),
        'hr': float(hour),
        'holiday': float(holiday_val),
        'weekday': float(weekday),
        'workingday': float(workingday),
        'temp': float(norm_temp),
        'hum': float(norm_hum),
        'windspeed': float(norm_wind),

        'season_1': 1.0 if season_code == 1 else 0.0,
        'season_2': 1.0 if season_code == 2 else 0.0,
        'season_3': 1.0 if season_code == 3 else 0.0,
        'season_4': 1.0 if season_code == 4 else 0.0,

        'weather_1': 1.0 if w_code == 1 else 0.0,
        'weather_2': 1.0 if w_code == 2 else 0.0,
        'weather_3': 1.0 if w_code == 3 else 0.0,
        'weather_4': 1.0 if w_code == 4 else 0.0,

        'hr_sin': float(np.sin(2 * np.pi * hour / 24)),
        'hr_cos': float(np.cos(2 * np.pi * hour / 24)),
        'mnth_sin': float(np.sin(2 * np.pi * mnth / 12)),
        'mnth_cos': float(np.cos(2 * np.pi * mnth / 12)),
        'weekday_sin': float(np.sin(2 * np.pi * weekday / 7)),
        'weekday_cos': float(np.cos(2 * np.pi * weekday / 7)),

        'is_rush_hour': 1.0 if hour in [7, 8, 9, 17, 18, 19] else 0.0,
        'is_weekend': float(is_weekend),
        'comfort_index': float(comfort_idx)
    }

    input_df = pd.DataFrame([[feat[col] for col in X.columns]], columns=X.columns)
    pred_count = max(0, int(round(model.predict(input_df)[0])))

    # Domain context
    if is_weekend:
        day_context = f"Weekend ({day_of_week_str}) · Leisure & Recreational Ridership"
    elif holiday_val:
        day_context = f"Official Holiday ({day_of_week_str}) · Holiday Schedule Pattern"
    elif feat['is_rush_hour']:
        day_context = f"Commute Rush Hour ({int(hour):02d}:00) · High Tidal Transit Flow"
    else:
        day_context = f"Weekday Standard ({int(hour):02d}:00) · Baseline Operational Flow"

    # Status categorization & alert themes
    if pred_count > 380:
        badge_bg = "#fef2f2"
        badge_color = "#dc2626"
        badge_border = "#fecaca"
        badge_dot = "#ef4444"
        status_title = "CRITICAL COMMUTER SURGE"
        status_desc = "High Demand · Priority Dock Replenishment Required"
        alert_bg = "#fff5f5"
        alert_border = "#f87171"
        alert_icon = "🚨"
        directive_title = "Priority Rebalancing Dispatch Activated"
        directive_text = (
            f"Deploy motorized rebalancing trucks immediately to stage reserve bicycles at residential and "
            f"metro hubs prior to {int(hour):02d}:00. Evacuate return docks in major commercial districts to "
            f"prevent dock-lock and user turn-aways. ({day_context})"
        )
    elif pred_count > 140:
        badge_bg = "#fffbeb"
        badge_color = "#b45309"
        badge_border = "#fde68a"
        badge_dot = "#f59e0b"
        status_title = "STEADY OPERATIONAL TURNOVER"
        status_desc = "Standard Volume · Balanced Transit Corridors"
        alert_bg = "#fffdf5"
        alert_border = "#fbbf24"
        alert_icon = "⚡"
        directive_title = "Standard Fleet Maintenance & Dock Leveling"
        directive_text = (
            f"Maintain station docks at approximately 50%–60% capacity. Monitor major arterial transfer "
            f"stations along transit corridors to accommodate ongoing commuter throughput. ({day_context})"
        )
    else:
        badge_bg = "#f0fdf4"
        badge_color = "#15803d"
        badge_border = "#bbf7d0"
        badge_dot = "#22c55e"
        status_title = "LOW OFF-PEAK WINDOW"
        status_desc = "Off-Peak · Fleet Capacity Available for Servicing"
        alert_bg = "#f6fef9"
        alert_border = "#4ade80"
        alert_icon = "🟢"
        directive_title = "Optimal Maintenance & Dock Servicing Window"
        directive_text = (
            f"Ideal operational window for preventative field maintenance, mobile battery replacements for "
            f"e-bikes, dock diagnostic sweeps, and workshop repairs with zero service disruption. ({day_context})"
        )

    # 1. Primary KPI Hero Card HTML
    html_card = f"""
    <div class="kpi-hero-card">
        <div class="kpi-top-row">
            <span class="kpi-caption">Forecasted Hourly Demand</span>
            <div class="kpi-status-badge" style="background:{badge_bg}; color:{badge_color}; border:1px solid {badge_border};">
                <span class="kpi-pulse-dot" style="background:{badge_dot};"></span>
                <span>{status_title}</span>
            </div>
        </div>
        <div class="kpi-main-number">
            {pred_count:,} <span class="kpi-unit">Bikes / Hour</span>
        </div>
        <div class="kpi-subtext">{status_desc}</div>
        <div class="kpi-chips-grid">
            <div class="kpi-chip">
                <span class="kpi-chip-label">Accuracy (R²)</span>
                <span class="kpi-chip-val">{test_r2*100:.1f}%</span>
            </div>
            <div class="kpi-chip">
                <span class="kpi-chip-label">Error Bound (MAE)</span>
                <span class="kpi-chip-val">±{test_mae:.1f} bikes</span>
            </div>
            <div class="kpi-chip">
                <span class="kpi-chip-label">Historical Baseline</span>
                <span class="kpi-chip-val">{pred_count - 189:+d} vs mean</span>
            </div>
            <div class="kpi-chip">
                <span class="kpi-chip-label">Prediction Horizon</span>
                <span class="kpi-chip-val">Day-Ahead</span>
            </div>
        </div>
    </div>
    """

    # 2. Logistics Directive HTML
    directive_html = f"""
    <div class="directive-card" style="background:{alert_bg}; border-left: 4px solid {alert_border};">
        <div class="directive-header">
            <span class="directive-icon">{alert_icon}</span>
            <div>
                <div class="directive-title">{directive_title}</div>
                <div class="directive-subtitle">{day_context}</div>
            </div>
        </div>
        <div class="directive-body">{directive_text}</div>
    </div>
    """

    # 3. Pipeline Indicators Table Markdown
    feat_summary = f"""
| Pipeline Parameter | Resolved State | Mathematical / Domain Significance |
| :--- | :--- | :--- |
| **Derived Season** | `{season_label}` | Quarterly astronomical binning (UCI specification) |
| **Schedule Type** | `{"Working Day (Commute Tidal Flow)" if workingday else "Non-Working / Weekend"}` | Discriminator of commuter rush vs leisure flow |
| **Rush Hour Multiplier** | `{"Active (Rush Peak)" if feat['is_rush_hour'] else "Inactive (Off-Peak)"}` | High weight on 07:00–09:00 & 17:00–19:00 |
| **Thermal Comfort Score** | `{comfort_idx:.3f}` | Combined temperature & humidity penalty metric |
| **Weather Telemetry** | `{weather_str}` | Scaled Temp: `{norm_temp:.2f}` · Hum: `{norm_hum:.2f}` · Wind: `{norm_wind:.2f}` |
    """

    return html_card, directive_html, feat_summary

# -----------------------------------------------------------------------------
# 4. CUSTOM CSS STYLING & MODERN THEME
# -----------------------------------------------------------------------------
custom_css = """
/* Base Container & Typography */
.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif !important;
    color: #1e293b;
}

/* Header / Hero Section */
.hero-header {
    background: linear-gradient(135deg, #090d16 0%, #0f172a 45%, #1e293b 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 20px;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
}

.hero-brand {
    display: flex;
    align-items: center;
    gap: 16px;
}

.hero-icon-pill {
    width: 52px;
    height: 52px;
    border-radius: 14px;
    background: linear-gradient(135deg, #2563eb 0%, #0284c7 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 26px;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
}

.hero-title-group h1 {
    font-size: 24px !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    color: #ffffff !important;
    margin: 0 0 4px 0 !important;
    line-height: 1.2 !important;
}

.hero-title-group p {
    font-size: 13px !important;
    color: #94a3b8 !important;
    margin: 0 !important;
    font-weight: 400 !important;
}

.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.hero-badge-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #e2e8f0;
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 12px;
    font-weight: 500;
    backdrop-filter: blur(4px);
}

.hero-badge-accent {
    background: rgba(37, 99, 235, 0.22);
    border-color: rgba(96, 165, 250, 0.45);
    color: #93c5fd;
    font-weight: 600;
}

/* Tabs Navigation Styling */
.tabs {
    border-bottom: none !important;
}
.tab-nav {
    border-bottom: 1px solid #e2e8f0 !important;
    margin-bottom: 22px !important;
    gap: 8px !important;
}
.tab-nav button {
    font-size: 14px !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
    border: none !important;
}
.tab-nav button.selected {
    background: #eff6ff !important;
    color: #1d4ed8 !important;
}

/* Section Cards */
.saas-card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 20px !important;
    margin-bottom: 16px !important;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04), 0 1px 2px -1px rgba(0, 0, 0, 0.04) !important;
}

.card-header-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid #f1f5f9;
}

.card-header-icon {
    font-size: 16px;
    width: 28px;
    height: 28px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
}

.card-header-title {
    font-size: 14px;
    font-weight: 700;
    color: #1e293b;
    letter-spacing: -0.01em;
}

.card-header-badge {
    margin-left: auto;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 9999px;
    background: #f1f5f9;
    color: #64748b;
}

/* Primary CTA Button */
#predict-btn {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 13px 24px !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 14px 0 rgba(37, 99, 235, 0.35) !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: pointer !important;
    width: 100% !important;
    margin-top: 6px !important;
}
#predict-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px 0 rgba(37, 99, 235, 0.45) !important;
    background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%) !important;
}
#predict-btn:active {
    transform: translateY(0) !important;
}

/* Primary KPI Hero Card (HTML Output) */
.kpi-hero-card {
    background: linear-gradient(145deg, #090d16 0%, #0f172a 60%, #1e293b 100%);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 14px;
    padding: 22px 24px;
    color: #ffffff;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.3);
    margin-bottom: 14px;
}
.kpi-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
}
.kpi-caption {
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 700;
    color: #94a3b8;
}
.kpi-status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 9999px;
    letter-spacing: 0.03em;
}
.kpi-pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0% { transform: scale(0.95); opacity: 0.8; }
    50% { transform: scale(1.25); opacity: 1; }
    100% { transform: scale(0.95); opacity: 0.8; }
}
.kpi-main-number {
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.1;
    color: #38bdf8;
    font-family: ui-monospace, SFMono-Regular, "Segoe UI Mono", monospace;
    margin-bottom: 4px;
}
.kpi-unit {
    font-size: 18px;
    font-weight: 500;
    color: #94a3b8;
    letter-spacing: 0;
}
.kpi-subtext {
    font-size: 13px;
    color: #cbd5e1;
    margin-bottom: 16px;
}
.kpi-chips-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    padding-top: 14px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
}
.kpi-chip {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 8px;
    padding: 8px 10px;
    text-align: center;
}
.kpi-chip-label {
    display: block;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 2px;
}
.kpi-chip-val {
    display: block;
    font-size: 13px;
    font-weight: 700;
    color: #f1f5f9;
}

/* Directive Logistics Card */
.directive-card {
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 14px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
}
.directive-header {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 8px;
}
.directive-icon {
    font-size: 20px;
    line-height: 1.2;
}
.directive-title {
    font-size: 14px;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.3;
}
.directive-subtitle {
    font-size: 12px;
    color: #64748b;
    margin-top: 2px;
}
.directive-body {
    font-size: 13px;
    line-height: 1.5;
    color: #334155;
    padding-left: 32px;
}

/* Benchmarks & Overview KPI Cards */
.bench-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 20px;
}
.bench-metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.bench-metric-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
    font-weight: 600;
    margin-bottom: 4px;
}
.bench-metric-value {
    font-size: 22px;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.02em;
}
.bench-metric-tag {
    font-size: 11px;
    color: #059669;
    font-weight: 600;
    margin-top: 4px;
}

/* Leaderboard Table */
.leaderboard-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    overflow: hidden;
    margin-bottom: 20px;
    font-size: 13px;
}
.leaderboard-table th {
    background: #f8fafc;
    color: #475569;
    font-weight: 600;
    padding: 12px 14px;
    text-align: left;
    border-bottom: 1px solid #e2e8f0;
}
.leaderboard-table td {
    padding: 12px 14px;
    border-bottom: 1px solid #f1f5f9;
    color: #334155;
}
.leaderboard-table tr:last-child td {
    border-bottom: none;
}
.leaderboard-table tr.champion-row {
    background: #f0fdf4;
    font-weight: 600;
}

/* Responsive adjustments */
@media (max-width: 900px) {
    .hero-header {
        flex-direction: column;
        align-items: flex-start;
        padding: 20px;
    }
    .kpi-chips-grid {
        grid-template-columns: repeat(2, 1fr);
    }
    .bench-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}
"""

theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]
)

# -----------------------------------------------------------------------------
# 5. GRADIO APPLICATION LAYOUT & WORKSPACE
# -----------------------------------------------------------------------------
with gr.Blocks(title="Capital Bikeshare Predictor") as demo:

    # Global SaaS Stylesheet Injection
    gr.HTML(f"<style>{custom_css}</style>")

    # 1. Header / Hero SaaS Bar
    gr.HTML(f"""
    <div class="hero-header">
        <div class="hero-brand">
            <div class="hero-icon-pill">🚲</div>
            <div class="hero-title-group">
                <h1>Capital Bikeshare Demand Forecaster</h1>
                <p>Intelligent Micromobility Fleet Optimization & Day-Ahead Rebalancing Engine · Washington D.C.</p>
            </div>
        </div>
        <div class="hero-badges">
            <div class="hero-badge-item"><span style="color:#22c55e;">●</span> Live Telemetry</div>
            <div class="hero-badge-item hero-badge-accent">⚡ XGBoost 2.0 Champion</div>
            <div class="hero-badge-item">🎯 R² = {test_r2*100:.1f}%</div>
            <div class="hero-badge-item">🛡️ Zero Target Leakage</div>
        </div>
    </div>
    """)

    with gr.Tabs():

        # =====================================================================
        # TAB 1: LIVE DEMAND PREDICTOR & DISPATCH ADVISORY
        # =====================================================================
        with gr.Tab("⚡ Live Forecast & Fleet Operations"):
            with gr.Row():
                # Left Column: User Telemetry Inputs
                with gr.Column(scale=5):

                    # Card 1: Calendar Settings
                    with gr.Group(elem_classes="saas-card"):
                        gr.HTML("""
                        <div class="card-header-bar">
                            <div class="card-header-icon">📅</div>
                            <div class="card-header-title">Temporal & Calendar Parameters</div>
                            <div class="card-header-badge">Step 1</div>
                        </div>
                        """)
                        with gr.Row():
                            month_in = gr.Dropdown(
                                list(MONTHS_MAP.keys()),
                                value="October",
                                label="Month of the Year",
                                info="Quarterly season auto-derived"
                            )
                            day_in = gr.Dropdown(
                                list(WEEKDAYS_MAP.keys()),
                                value="Monday",
                                label="Day of Week"
                            )

                        with gr.Row():
                            hour_in = gr.Slider(
                                0, 23,
                                value=8,
                                step=1,
                                label="Hour of the Day (0–23)",
                                info="Rush peaks: 07:00–09:00 & 17:00–19:00"
                            )
                            holiday_in = gr.Checkbox(
                                value=False,
                                label="Official Public Holiday?",
                                info="Replaces commuter pattern with holiday leisure"
                            )

                    # Card 2: Environmental Telemetry
                    with gr.Group(elem_classes="saas-card"):
                        gr.HTML("""
                        <div class="card-header-bar">
                            <div class="card-header-icon">🌦️</div>
                            <div class="card-header-title">Meteorological & Environmental Sensors</div>
                            <div class="card-header-badge">Step 2</div>
                        </div>
                        """)
                        with gr.Row():
                            temp_in = gr.Slider(
                                -5.0, 40.0,
                                value=20.0,
                                step=0.5,
                                label="Temperature (°C)",
                                info="Optimal comfort zone: 15°C–25°C"
                            )
                            hum_in = gr.Slider(
                                0.0, 100.0,
                                value=50.0,
                                step=1.0,
                                label="Relative Humidity (%)",
                                info="Penalizes demand above 65%"
                            )

                        with gr.Row():
                            wind_in = gr.Slider(
                                0.0, 60.0,
                                value=12.0,
                                step=1.0,
                                label="Wind Speed (km/h)",
                                info="Moderate breeze: 10–20 km/h"
                            )
                            weather_in = gr.Dropdown(
                                list(WEATHER_MAP.keys()),
                                value="Clear / Partly Cloudy",
                                label="Weather Condition Severity"
                            )

                    # Primary Action CTA
                    btn = gr.Button("⚡ Generate Real-Time Demand Forecast", variant="primary", elem_id="predict-btn")

                # Right Column: Output KPI Dashboard & Action Directives
                with gr.Column(scale=6):
                    with gr.Group(elem_classes="saas-card"):
                        gr.HTML("""
                        <div class="card-header-bar">
                            <div class="card-header-icon">📊</div>
                            <div class="card-header-title">Real-Time Operational Output & Logistics Directive</div>
                            <div class="card-header-badge" style="background:#e0f2fe; color:#0369a1;">Real-Time AI</div>
                        </div>
                        """)
                        out_card = gr.HTML()
                        out_action = gr.HTML()

                    with gr.Accordion("🔍 Engineering Feature Representation & Pipeline Breakdown", open=False):
                        out_feats = gr.Markdown()

            # Wire Click Event
            btn.click(
                fn=predict_demand,
                inputs=[month_in, day_in, holiday_in, hour_in, temp_in, hum_in, wind_in, weather_in],
                outputs=[out_card, out_action, out_feats]
            )

            # Trigger initial forecast on page load
            demo.load(
                fn=predict_demand,
                inputs=[month_in, day_in, holiday_in, hour_in, temp_in, hum_in, wind_in, weather_in],
                outputs=[out_card, out_action, out_feats]
            )

            # Interactive One-Click Viva Demonstration Presets
            gr.Markdown("---")
            gr.Markdown("### ⚡ Live Demonstration Presets (Click Any Scenario to Test Instantly)")
            gr.Examples(
                examples=[
                    ["October", "Monday", False, 8, 18.0, 50.0, 12.0, "Clear / Partly Cloudy"],
                    ["October", "Tuesday", False, 17, 20.0, 45.0, 10.0, "Clear / Partly Cloudy"],
                    ["October", "Monday", False, 8, 6.0, 95.0, 32.0, "Heavy Rain / Storm / Fog"],
                    ["July", "Saturday", False, 14, 28.0, 40.0, 10.0, "Clear / Partly Cloudy"],
                    ["January", "Wednesday", False, 3, -2.0, 80.0, 15.0, "Mist / Overcast"],
                    ["July", "Friday", True, 15, 26.0, 50.0, 14.0, "Clear / Partly Cloudy"]
                ],
                inputs=[month_in, day_in, holiday_in, hour_in, temp_in, hum_in, wind_in, weather_in],
                outputs=[out_card, out_action, out_feats],
                fn=predict_demand,
                cache_examples=False,
                label="Pre-Configured Operational Scenarios"
            )

        # =====================================================================
        # TAB 2: MODEL BENCHMARK & COMPARATIVE EVALUATION
        # =====================================================================
        with gr.Tab("📈 Model Architecture & Empirical Benchmark"):
            gr.HTML(f"""
            <div class="bench-grid">
                <div class="bench-metric-card">
                    <div class="bench-metric-label">Champion Test R²</div>
                    <div class="bench-metric-value">{test_r2:.4f}</div>
                    <div class="bench-metric-tag">Top Ranked Architecture</div>
                </div>
                <div class="bench-metric-card">
                    <div class="bench-metric-label">Mean Error (MAE)</div>
                    <div class="bench-metric-value">±{test_mae:.1f} bikes</div>
                    <div class="bench-metric-tag">Out-of-sample benchmark</div>
                </div>
                <div class="bench-metric-card">
                    <div class="bench-metric-label">Root Mean Sq. Error</div>
                    <div class="bench-metric-value">{test_rmse:.1f} bikes</div>
                    <div class="bench-metric-tag">Penalizes large misses</div>
                </div>
                <div class="bench-metric-card">
                    <div class="bench-metric-label">Dataset Records</div>
                    <div class="bench-metric-value">17,379</div>
                    <div class="bench-metric-tag">Washington D.C. Fleet</div>
                </div>
            </div>

            <table class="leaderboard-table">
                <thead>
                    <tr>
                        <th>Rank</th>
                        <th>Model Architecture</th>
                        <th>MAE (bikes)</th>
                        <th>RMSE (bikes)</th>
                        <th>Test R² Score</th>
                        <th>5-Fold CV R²</th>
                        <th>Architectural Role</th>
                    </tr>
                </thead>
                <tbody>
                    <tr class="champion-row">
                        <td>🥇 1</td>
                        <td><strong>XGBoost Regressor (Tuned)</strong></td>
                        <td><strong>41.37</strong></td>
                        <td><strong>64.16</strong></td>
                        <td><strong>0.9153</strong></td>
                        <td><strong>0.8059</strong></td>
                        <td>🏆 Production Champion Model (Deployed)</td>
                    </tr>
                    <tr>
                        <td>🥈 2</td>
                        <td>Gradient Boosting Regressor</td>
                        <td>43.01</td>
                        <td>65.77</td>
                        <td>0.9110</td>
                        <td>0.7899</td>
                        <td>Second-Order Ensemble Benchmark</td>
                    </tr>
                    <tr>
                        <td>🥉 3</td>
                        <td>Random Forest Regressor</td>
                        <td>50.74</td>
                        <td>76.81</td>
                        <td>0.8786</td>
                        <td>0.6814</td>
                        <td>Bagging Ensemble Baseline (n=50)</td>
                    </tr>
                    <tr>
                        <td>4</td>
                        <td>Support Vector Regressor (SVR)</td>
                        <td>58.18</td>
                        <td>90.43</td>
                        <td>0.8318</td>
                        <td>0.8516</td>
                        <td>RBF Kernel (Highest CV Stability)</td>
                    </tr>
                    <tr>
                        <td>5</td>
                        <td>Decision Tree (CART)</td>
                        <td>60.01</td>
                        <td>93.63</td>
                        <td>0.8197</td>
                        <td>0.5640</td>
                        <td>Pruned Baseline (max_depth=18)</td>
                    </tr>
                    <tr>
                        <td>6</td>
                        <td>Linear Regression (OLS)</td>
                        <td>104.45</td>
                        <td>142.84</td>
                        <td>0.5803</td>
                        <td>0.4897</td>
                        <td>Closed-Form Normal Equation</td>
                    </tr>
                    <tr>
                        <td>7</td>
                        <td>Ridge Regression (L2)</td>
                        <td>104.70</td>
                        <td>145.24</td>
                        <td>0.5661</td>
                        <td>0.4973</td>
                        <td>Regularized Linear Model (alpha=1000)</td>
                    </tr>
                </tbody>
            </table>
            """)

            gr.Markdown(r"""
            ### Core Engineering Rigor Highlights:
            1. **Zero Target Leakage Guarantee:** `casual` and `registered` columns were strictly excluded from model training since $cnt = casual + registered$. Predictions rely strictly on exogenous weather and temporal factors available a day ahead.
            2. **Cyclical Temporal Encoding:** Hour of day ($0 \dots 23$) and Month ($1 \dots 12$) were encoded using trigonometric $\sin$ and $\cos$ transformations to ensure 23:00 and 00:00 remain mathematically adjacent.
            3. **Outlier Winsorization:** Extreme high-demand commuter surges were capped at the $Q_3 + 1.5 \times \text{IQR}$ threshold rather than discarded, preserving vital peak rush-hour patterns.
            """)

        # =====================================================================
        # TAB 3: ACADEMIC & TEAM GOVERNANCE
        # =====================================================================
        with gr.Tab("👥 Academic & Team Governance"):
            gr.HTML("""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:20px; margin-bottom:20px;">
                <h3 style="margin:0 0 6px 0; color:#0f172a; font-size:18px;">Module IT2011 — Artificial Intelligence and Machine Learning</h3>
                <p style="margin:0; color:#64748b; font-size:13px;">Faculty of Computing • Year 2 Semester 1 (2026) · Group Evaluation</p>
                <div style="margin-top:12px; display:flex; gap:10px; flex-wrap:wrap;">
                    <span style="background:#f1f5f9; padding:4px 10px; border-radius:6px; font-size:12px; font-weight:600; color:#475569;">Domain: Micromobility Fleet Optimization</span>
                    <span style="background:#f1f5f9; padding:4px 10px; border-radius:6px; font-size:12px; font-weight:600; color:#475569;">Dataset: Capital Bikeshare (UCI ML Repository)</span>
                </div>
            </div>

            <table class="leaderboard-table">
                <thead>
                    <tr>
                        <th>Student Name</th>
                        <th>Student ID</th>
                        <th>Assigned Technical Specialization</th>
                        <th>Core Deliverables & Individual Notebook</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="background:#f8fafc; font-weight:600;">
                        <td><strong>M.H.M. Basith</strong></td>
                        <td><span style="background:#dbeafe; color:#1e40af; padding:2px 8px; border-radius:4px; font-family:monospace;">IT25100552</span></td>
                        <td><strong>Categorical Encoding & Pipeline Integration (Lead)</strong></td>
                        <td><code>IT25100552_Preprocessing_CategoricalEncoding.ipynb</code>, <code>Model_2_Ridge_Regression.ipynb</code>, Deployment Apps</td>
                    </tr>
                    <tr>
                        <td>K.J. Jaswinth</td>
                        <td><span style="background:#f1f5f9; color:#475569; padding:2px 8px; border-radius:4px; font-family:monospace;">IT25100569</span></td>
                        <td>Data Quality & Missing Data Imputation</td>
                        <td><code>IT25100569_Preprocessing_MissingData.ipynb</code>, <code>Model_1_Linear_Regression.ipynb</code></td>
                    </tr>
                    <tr>
                        <td>M.K.P.P. Ranawake</td>
                        <td><span style="background:#f1f5f9; color:#475569; padding:2px 8px; border-radius:4px; font-family:monospace;">IT25100561</span></td>
                        <td>Outlier Detection & IQR Winsorization Treatment</td>
                        <td><code>IT25100561_Preprocessing_OutlierDetection.ipynb</code>, <code>Model_3_Decision_Tree.ipynb</code></td>
                    </tr>
                    <tr>
                        <td>H.M.M.P. Herath</td>
                        <td><span style="background:#f1f5f9; color:#475569; padding:2px 8px; border-radius:4px; font-family:monospace;">IT25100559</span></td>
                        <td>Feature Scaling & Normalization Pipelines</td>
                        <td><code>IT25100559_Preprocessing_NormalizationScaling.ipynb</code>, <code>Model_4_Random_Forest.ipynb</code></td>
                    </tr>
                    <tr>
                        <td>S.M.L.M.B. Senanayake</td>
                        <td><span style="background:#f1f5f9; color:#475569; padding:2px 8px; border-radius:4px; font-family:monospace;">IT25100585</span></td>
                        <td>Feature Engineering & Collinearity Mitigation</td>
                        <td><code>IT25100585_Preprocessing_FeatureEngineering.ipynb</code>, <code>Model_5_XGBoost.ipynb</code></td>
                    </tr>
                    <tr>
                        <td>H.M.T.D. Herath</td>
                        <td><span style="background:#f1f5f9; color:#475569; padding:2px 8px; border-radius:4px; font-family:monospace;">IT25100644</span></td>
                        <td>Feature Selection & Dimensionality Reduction</td>
                        <td><code>IT25100644_Preprocessing_FeatureSelection.ipynb</code>, <code>Model_6_SVR.ipynb</code></td>
                    </tr>
                </tbody>
            </table>
            """)

if __name__ == "__main__":
    share_flag = "--share" in sys.argv
    print(f"Launching Gradio UI (share={share_flag})...")
    demo.launch(share=share_flag, inbrowser=True)
