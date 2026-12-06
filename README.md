# 🚲 Capital Bikeshare Demand Forecasting

End-to-end machine learning pipeline and full-stack forecasting dashboard for predicting hourly bike-sharing demand in Washington, D.C. using the Capital Bikeshare dataset (17,379 hourly records).

Includes a **Next.js + React** telemetry dashboard backed by **FastAPI**, alongside **Gradio** and **Streamlit** interfaces, 7 benchmarked regression models, and a full preprocessing notebook suite.

---

## ✨ Key Features

- **Leakage-Free Time-Series Validation:** Uses a strict chronological 80/20 train-test split (`shuffle=False`) to preserve temporal order.
- **Full Preprocessing & Feature Engineering:** Missing data audit, outlier detection, one-hot encoding for seasons/weather, cyclical encodings (`hr_sin`/`hr_cos`, `mnth_sin`/`mnth_cos`, `weekday_sin`/`weekday_cos`), `is_rush_hour`, `is_weekend`, and `comfort_index`.
- **7-Model Benchmarking:** Evaluated Linear Regression, Ridge Regression, Decision Tree, SVR, Random Forest, Gradient Boosting, and XGBoost.
- **Interactive Next.js Dashboard:**
  - Real-time hourly demand predictions & operational rebalancing directives (*Surge*, *Steady*, *Off-Peak*).
  - Interactive 24-hour demand curve (click any hour bar to inspect).
  - Quick scenario presets (*Morning Rush*, *Evening Commute*, *Weekend Leisure*, *Stormy Off-Peak*).
  - Live feature telemetry and 7-model benchmark comparison.

---

## 📊 Model Benchmarks

Evaluated on the held-out 20% chronological test split (`Results/models/*_metrics.json`):

| Model | Test R² | CV R² | MAE (bikes/hr) | RMSE (bikes/hr) |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Champion)** | **0.9153** | 0.8059 | **41.37** | **64.16** |
| Gradient Boosting | 0.9110 | 0.7899 | 43.01 | 65.77 |
| Random Forest | 0.8786 | 0.6814 | 50.74 | 76.81 |
| SVR | 0.8318 | 0.8516 | 58.18 | 90.43 |
| Decision Tree | 0.8197 | 0.5640 | 60.01 | 93.63 |
| Linear Regression | 0.5803 | 0.4897 | 104.45 | 142.84 |
| Ridge Regression | 0.5661 | 0.4973 | 104.70 | 145.24 |

---

## 🗂️ Project Structure

```text
├── backend/
│   └── main.py                 # FastAPI ML inference API (/api/health, /api/predict, /api/benchmarks)
├── frontend/                   # Next.js (App Router, TypeScript, Tailwind CSS) dashboard
├── Results/models/             # Saved model evaluation metrics (*_metrics.json) and plots
├── EDA/                        # Exploratory data analysis visualizations
├── app.py                      # Gradio interactive dashboard
├── gradio_app.py               # Gradio app variant
├── streamlit_app.py            # Streamlit interactive dashboard
├── hour.csv / day.csv          # Raw UCI Capital Bikeshare datasets
├── hour_processed.csv          # Engineered & scaled dataset (17,379 rows)
├── Full_Preprocessing_Combined.ipynb
├── IT25100*_Preprocessing_*.ipynb
└── requirements.txt
```

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10+**
- **Node.js 20+** and **npm**

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
pip install fastapi uvicorn
```

### 2. Run the Next.js + FastAPI Stack (Recommended)

**Terminal 1 — Start the FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
python -m uvicorn backend.main:app --reload --port 8000
```

**Terminal 2 — Start the Next.js Frontend (`http://localhost:3000`):**
```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** in your browser.

### 3. Alternative UIs (Gradio / Streamlit)
```bash
# Gradio
python app.py

# Streamlit
streamlit run streamlit_app.py
```

---

## 📚 Dataset Citation

Hadi Fanaee-T and Joao Gama, *"Event labeling combining ensemble detectors and background knowledge"*, Progress in Artificial Intelligence (2013), pp. 1–15, Springer Berlin Heidelberg.
