import os
import numpy as np
import pandas as pd
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

print("Loading dataset and training Day-Ahead XGBoost model...")

# -----------------------------------------------------------------------------
# 1. LOAD PREPROCESSED DATA & TRAIN MODEL
# -----------------------------------------------------------------------------
path = "hour_processed.csv"
if not os.path.exists(path):
    if os.path.exists("Results/hour_processed.csv"):
        path = "Results/hour_processed.csv"
    else:
        raise FileNotFoundError("Could not find hour_processed.csv")

df = pd.read_csv(path)

n_missing = df.isnull().sum().sum()
if n_missing > 0:
    raise ValueError(f"Corrupt input file: {n_missing} unexpected NaNs found in {path}")

# Separate features and target
X = df.drop(columns=['cnt']).astype(float)
y = df['cnt'].astype(float)

# 80/20 Chronological Split (Preserves time-series continuity)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Train Champion Model (Tuned XGBoost)
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Calculate test accuracy benchmarks
preds = model.predict(X_test)
test_r2  = r2_score(y_test, preds)
test_mae = mean_absolute_error(y_test, preds)

print(f"Model ready! Test R²: {test_r2:.4f} | Test MAE: {test_mae:.2f} bikes")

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
    Derives season strictly from month per UCI quarterly definitions:
    1: Spring (Jan-Mar), 2: Summer (Apr-Jun), 3: Fall (Jul-Sep), 4: Winter (Oct-Dec)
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

    # Normalization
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
        day_context = f"Weekend ({day_of_week_str}) — Recreational and tourist leisure ridership."
    elif holiday_val:
        day_context = f"Official Holiday ({day_of_week_str}) — Non-commute leisure pattern."
    elif feat['is_rush_hour']:
        day_context = f"Commute Rush Hour ({int(hour)}:00) — High tidal corridor traffic."
    else:
        day_context = f"Weekday Standard Turnover ({int(hour)}:00) — Baseline operational demand."

    # Categorize status & recommendation
    if pred_count > 380:
        badge_color = "#ef4444"
        badge_bg = "#fef2f2"
        badge_border = "#fca5a5"
        status_title = "CRITICAL COMMUTER SURGE"
        status_desc = "Severe dock depletion expected at residential origin hubs."
        directive = f"🚨 **Priority Rebalancing Alert:** Dispatch motorized rebalancing vans immediately. Stage extra bicycles at transit hubs before {int(hour)}:00. Clear return docks in commercial business districts to prevent docking failures. ({day_context})"
    elif pred_count > 140:
        badge_color = "#f59e0b"
        badge_bg = "#fffbeb"
        badge_border = "#fde68a"
        status_title = "STEADY OPERATIONAL TURNOVER"
        status_desc = "Normal active transit traffic across metropolitan stations."
        directive = f"⚡ **Standard Fleet Maintenance:** Maintain docks at nominal ~60% capacity. Monitor high-turnover transfer hubs along major arterial bike lanes. ({day_context})"
    else:
        badge_color = "#10b981"
        badge_bg = "#f0fdf4"
        badge_border = "#a7f3d0"
        status_title = "LOW OFF-PEAK WINDOW"
        status_desc = "Minimal ridership volume; fleet capacity underutilized."
        directive = f"🟢 **Fleet Servicing Window:** Safe operational window for field technician inspections, damaged dock repairs, and e-bike battery recharging cycles. ({day_context})"

    # HTML Card Display for Primary Metric
    html_card = f"""
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: white; padding: 24px; border-radius: 12px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); margin-bottom: 16px;">
        <div style="font-size: 13px; text-transform: uppercase; letter-spacing: 0.1em; color: #94a3b8; font-weight: 600;">Forecasted Rental Demand</div>
        <div style="font-size: 48px; font-weight: 800; color: #38bdf8; margin: 8px 0; font-family: ui-monospace, SFMono-Regular, monospace;">
            {pred_count:,} <span style="font-size: 20px; font-weight: 500; color: #cbd5e1;">Bikes / Hour</span>
        </div>
        <div style="display: inline-block; background-color: {badge_bg}; color: {badge_color}; border: 1px solid {badge_border}; font-weight: 700; font-size: 12px; padding: 4px 12px; border-radius: 9999px;">
            {status_title} • {status_desc}
        </div>
    </div>
    """

    # Feature Breakdown Table
    feat_summary = f"""
| Pipeline Indicator | Computed Value | Operational Significance |
| :--- | :--- | :--- |
| **Derived Season** | `{season_label}` | UCI quarterly calendar binning |
| **Day Classification** | `{"Working Day" if workingday else "Non-Working Day / Weekend"}` | Discriminator of commute vs leisure flow |
| **Rush Hour Flag** | `{"Active (Rush Hour)" if feat['is_rush_hour'] else "Inactive (Off-Peak)"}` | 07:00-09:00 & 17:00-19:00 peak weight |
| **Thermal Comfort Index** | `{comfort_idx:.3f}` | Combined temperature & humidity penalty |
| **Normalized Weather** | `Temp: {norm_temp:.2f} / Hum: {norm_hum:.2f}` | Scaled for mathematical convergence |
    """

    return html_card, directive, feat_summary

# -----------------------------------------------------------------------------
# 4. PROFESSIONAL GRADIO INTERFACE (CUSTOM THEME & TABS)
# -----------------------------------------------------------------------------
custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
}
.header-box {
    background: linear-gradient(135deg, #002060 0%, #1e3a8a 100%);
    color: white;
    padding: 24px 32px;
    border-radius: 12px;
    margin-bottom: 20px;
    box-shadow: 0 4px 12px rgba(0, 32, 96, 0.15);
}
.header-box h1 {
    color: white !important;
    margin: 0 0 6px 0 !important;
    font-size: 26px !important;
    font-weight: 700 !important;
}
.header-box p {
    color: #cbd5e1 !important;
    margin: 0 !important;
    font-size: 14px !important;
}
.badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.15);
    color: #e2e8f0;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 500;
    margin-right: 8px;
    margin-top: 10px;
}
"""

theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate"
)

with gr.Blocks(title="Capital Bikeshare Predictor") as demo:

    # Professional Institutional Header
    gr.HTML("""
    <div class="header-box">
        <h1>🚲 Capital Bikeshare Demand Forecasting System</h1>
        <p>Faculty of Computing • IT2011 Artificial Intelligence and Machine Learning Capstone</p>
        <div>
            <span class="badge">Model: Tuned XGBoost Regressor</span>
            <span class="badge">Validation Benchmark: R² = 0.9153 | MAE = ±41.37 Bikes</span>
            <span class="badge">Dataset: Capital Bikeshare (17,379 Records)</span>
            <span class="badge">Integrity: Zero Target Leakage</span>
        </div>
    </div>
    """)

    with gr.Tabs():

        # =====================================================================
        # TAB 1: LIVE OPERATIONS PREDICTOR
        # =====================================================================
        with gr.Tab("⚡ Live Demand Predictor & Dispatch Advisory"):
            with gr.Row():
                # Left Column: User Telemetry Inputs
                with gr.Column(scale=5):
                    gr.Markdown("### 📅 1. Calendar & Temporal Settings")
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
                            info="Peak commute surge hours: 07:00–09:00 & 17:00–19:00"
                        )
                        holiday_in = gr.Checkbox(
                            value=False,
                            label="Official Public Holiday?",
                            info="Removes working-day commute assumption"
                        )

                    gr.Markdown("### 🌦️ 2. Meteorological & Environmental Telemetry")
                    with gr.Row():
                        temp_in = gr.Slider(
                            -5.0, 40.0,
                            value=18.0,
                            step=0.5,
                            label="Temperature (°C)",
                            info="Standard comfort threshold: 15°C–25°C"
                        )
                        hum_in = gr.Slider(
                            0.0, 100.0,
                            value=50.0,
                            step=1.0,
                            label="Relative Humidity (%)",
                            info="High humidity penalizes ridership"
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

                    btn = gr.Button("🚀 Run Real-Time Demand Forecast", variant="primary", size="lg")

                # Right Column: Output KPI Dashboard
                with gr.Column(scale=6):
                    gr.Markdown("### 📊 Operational Forecast & Rebalancing Dashboard")
                    out_card = gr.HTML()
                    out_action = gr.Markdown()
                    
                    with gr.Accordion("🔍 Engineering Feature Representation & Pipeline Breakdown", open=True):
                        out_feats = gr.Markdown()

            # Wire Click Event
            btn.click(
                fn=predict_demand,
                inputs=[month_in, day_in, holiday_in, hour_in, temp_in, hum_in, wind_in, weather_in],
                outputs=[out_card, out_action, out_feats]
            )

            # Trigger initial forecast on load
            demo.load(
                fn=predict_demand,
                inputs=[month_in, day_in, holiday_in, hour_in, temp_in, hum_in, wind_in, weather_in],
                outputs=[out_card, out_action, out_feats]
            )

            # Interactive One-Click Viva Demonstration Presets
            gr.Markdown("---")
            gr.Markdown("### ⚡ Viva Examination Demonstration Scenarios (Click Any Preset to Test Live)")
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
                label="Pre-Configured Operational Test Cases"
            )

        # =====================================================================
        # TAB 2: MODEL BENCHMARK & COMPARATIVE EVALUATION
        # =====================================================================
        with gr.Tab("📈 Model Architecture & Empirical Benchmark"):
            gr.Markdown(r"""
            ## Empirical Evaluation & Model Selection (IT2011 Coursework)

            Our team evaluated six candidate regression architectures following systematic hyperparameter tuning using 5-fold cross-validation on the training set. Models were evaluated against unseen chronological test data (20% split).

            ### Comparative Performance Leaderboard

            | Rank | Model Architecture | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | Test R² Score | 5-Fold CV R² | Architectural Role |
            | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
            | **1** | **XGBoost Regressor** | **41.37 bikes** | **64.16 bikes** | **0.9153** | **0.8059** | **🏆 Production Champion Model (Deployed)** |
            | 2 | Gradient Boosting | 43.01 bikes | 65.77 bikes | 0.9110 | 0.7899 | Second-Order Ensemble Benchmark |
            | 3 | Random Forest Regressor | 50.74 bikes | 76.81 bikes | 0.8786 | 0.6814 | Robust Bagging Baseline (100 Trees) |
            | 4 | Support Vector Regressor (SVR) | 58.18 bikes | 90.43 bikes | 0.8318 | 0.8516 | RBF Kernel (Highest CV Stability) |
            | 5 | Decision Tree (CART) | 60.01 bikes | 93.63 bikes | 0.8197 | 0.5640 | Tuned Max Depth = 10 (Pruned Baseline) |
            | 6 | Linear Regression (OLS) | 104.45 bikes | 142.84 bikes | 0.5803 | 0.4897 | Linear Baseline (Normal Equation) |

            ---

            ### Key Engineering Rigor Highlights:
            1. **Zero Target Leakage Guarantee:** `casual` and `registered` columns were strictly excluded from model training since $cnt = casual + registered$. Predictions rely strictly on exogenous weather and temporal factors available a day ahead.
            2. **Cyclical Temporal Encoding:** Hour of day ($0 \dots 23$) and Month ($1 \dots 12$) were encoded using trigonometric $\sin$ and $\cos$ transformations to ensure 23:00 and 00:00 remain mathematically adjacent.
            3. **Outlier Winsorization:** Extreme high-demand commuter surges were capped at the $Q_3 + 1.5 \times \text{IQR}$ threshold rather than discarded, preserving vital peak rush-hour patterns.
            """)

        # =====================================================================
        # TAB 3: ACADEMIC & TEAM METADATA
        # =====================================================================
        with gr.Tab("👥 Academic & Team Governance"):
            gr.Markdown("""
            ## Module IT2011 — Artificial Intelligence and Machine Learning
            **Faculty of Computing • Year 2 Semester 1 (2026)**
            **Project Domain:** Intelligent Urban Transportation & Micromobility Fleet Optimization  
            **Dataset:** Capital Bikeshare System (Washington D.C.) via UCI Machine Learning Repository  

            ---

            ### Student Group Contribution & Module Allocation

            | Student Name | Student ID | Assigned Technical Specialization | Core Deliverables |
            | :--- | :---: | :--- | :--- |
            | **M.H.M. Basith** | **IT25100552** | **Categorical Encoding & Pipeline Integration (Lead)** | `Full_Preprocessing_Combined.ipynb`, Gradio & Streamlit Apps |
            | K.J. Jaswinth | IT25100569 | Data Quality & Missing Data Imputation | Data completeness verification & missingness heatmap |
            | M.K.P.P. Ranawake | IT25100585 | Outlier Detection & IQR Winsorization Treatment | Boxplot analytics & extreme surge capping |
            | H.M.M.P. Herath | IT25100559 | Feature Scaling & Normalization Pipelines | StandardScaler evaluation & distribution analysis |
            | S.M.L.M.B. Senanayake | IT25100561 | Feature Engineering & Collinearity Mitigation | Rush hour indicators & multicollinearity pruning |
            | H.M.T.D. Herath | IT25100644 | Feature Selection & Dimensionality Reduction | Tree feature importance & PCA scree analysis |

            ---
            *Final Group Documentation submitted in partial fulfillment of the final evaluation requirements for IT2011.*
            """)

if __name__ == "__main__":
    # Launch with automatic browser tab opening, public sharing, and professional theme
    demo.launch(share=True, inbrowser=True, theme=theme, css=custom_css)
