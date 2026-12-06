"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bike,
  Calendar,
  CheckCircle2,
  CloudRain,
  Compass,
  Gauge,
  RefreshCw,
  Thermometer,
  Wind,
  Zap,
} from "lucide-react";
import { HourlyDemandChart } from "@/components/HourlyDemandChart";
import { ModelBenchmarks } from "@/components/ModelBenchmarks";
import {
  BenchmarkModel,
  MONTHS,
  PredictRequest,
  PredictResponse,
  SCENARIO_PRESETS,
  WEATHER_OPTIONS,
  WEEKDAYS,
} from "@/lib/types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

const DEFAULT_REQUEST: PredictRequest = SCENARIO_PRESETS[0].values;

export default function DashboardPage() {
  const [form, setForm] = useState<PredictRequest>(DEFAULT_REQUEST);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkModel[]>([]);
  const [activeTab, setActiveTab] = useState<"telemetry" | "benchmarks">(
    "telemetry"
  );
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/benchmarks`)
      .then((res) => (res.ok ? res.json() : Promise.reject(res.statusText)))
      .then((data) => setBenchmarks(data.models ?? []))
      .catch(() => {
        // Handled by main prediction error state if backend is offline
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const res = await fetch(`${API_BASE}/api/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(form),
          signal: controller.signal,
        });
        if (!res.ok) {
          throw new Error(`API returned ${res.status}`);
        }
        const data: PredictResponse = await res.json();
        setPrediction(data);
        setError(null);
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setError(
            "FastAPI backend is not reachable on http://127.0.0.1:8000."
          );
        }
      } finally {
        setLoading(false);
      }
    }, 120);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [form]);

  const tierStyles = {
    surge: {
      badge: "border-rose-200 bg-rose-50 text-rose-700",
      dot: "bg-rose-500",
      alert: "border-l-rose-500 bg-rose-50/70",
      icon: AlertTriangle,
      iconColor: "text-rose-600",
    },
    steady: {
      badge: "border-amber-200 bg-amber-50 text-amber-800",
      dot: "bg-amber-500",
      alert: "border-l-amber-500 bg-amber-50/70",
      icon: Zap,
      iconColor: "text-amber-600",
    },
    offpeak: {
      badge: "border-emerald-200 bg-emerald-50 text-emerald-700",
      dot: "bg-emerald-500",
      alert: "border-l-emerald-500 bg-emerald-50/70",
      icon: CheckCircle2,
      iconColor: "text-emerald-600",
    },
  };

  const currentTier =
    tierStyles[prediction?.advisory.tier ?? "steady"];
  const DirectiveIcon = currentTier.icon;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Navigation / Telemetry Header */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-900 text-white shadow-xs">
              <Bike className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900 sm:text-lg">
                Capital Bikeshare · Demand Forecasting
              </h1>
              <p className="text-xs text-slate-500">
                Washington D.C. Hourly Mobility Telemetry &amp; Fleet Rebalancing
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {prediction ? (
              <span className="inline-flex items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-800">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                {prediction.metrics.engine} · R²{" "}
                {(prediction.metrics.r2 * 100).toFixed(1)}%
              </span>
            ) : (
              <span className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
                <RefreshCw className="h-3 w-3 animate-spin" />
                Connecting to ML API…
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        {error && (
          <div className="mb-6 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900">
            <div className="font-semibold">Backend Connection Required</div>
            <p className="mt-1 text-rose-700">
              {error} Start the FastAPI inference server from the project root:
            </p>
            <pre className="mt-2 overflow-x-auto rounded-lg bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100">
              python -m uvicorn backend.main:app --reload --port 8000
            </pre>
          </div>
        )}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Control Rail */}
          <aside className="space-y-5 lg:col-span-4">
            {/* Quick Scenario Presets */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Quick Scenarios
                </h2>
                <Compass className="h-4 w-4 text-slate-400" />
              </div>
              <div className="grid grid-cols-2 gap-2">
                {SCENARIO_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => setForm(preset.values)}
                    className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-left text-xs font-medium text-slate-700 transition hover:border-slate-300 hover:bg-slate-100 active:scale-[0.99]"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </section>

            {/* Calendar & Time Controls */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="mb-4 flex items-center gap-2">
                <Calendar className="h-4 w-4 text-slate-500" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Calendar &amp; Time Window
                </h2>
              </div>

              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label
                      htmlFor="month-select"
                      className="mb-1 block text-xs font-medium text-slate-600"
                    >
                      Month
                    </label>
                    <select
                      id="month-select"
                      value={form.month}
                      onChange={(e) =>
                        setForm((prev) => ({ ...prev, month: e.target.value }))
                      }
                      className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-emerald-500 focus:bg-white focus:outline-none"
                    >
                      {MONTHS.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="weekday-select"
                      className="mb-1 block text-xs font-medium text-slate-600"
                    >
                      Day of Week
                    </label>
                    <select
                      id="weekday-select"
                      value={form.dayOfWeek}
                      onChange={(e) =>
                        setForm((prev) => ({
                          ...prev,
                          dayOfWeek: e.target.value,
                        }))
                      }
                      className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-emerald-500 focus:bg-white focus:outline-none"
                    >
                      {WEEKDAYS.map((d) => (
                        <option key={d} value={d}>
                          {d}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <label
                      htmlFor="hour-slider"
                      className="font-medium text-slate-600"
                    >
                      Hour of Day
                    </label>
                    <span className="font-mono font-semibold tabular-nums text-slate-900">
                      {String(form.hour).padStart(2, "0")}:00
                    </span>
                  </div>
                  <input
                    id="hour-slider"
                    type="range"
                    min={0}
                    max={23}
                    step={1}
                    value={form.hour}
                    onChange={(e) =>
                      setForm((prev) => ({
                        ...prev,
                        hour: Number(e.target.value),
                      }))
                    }
                    className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-emerald-600"
                  />
                  <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
                    <span>00:00</span>
                    <span>12:00</span>
                    <span>23:00</span>
                  </div>
                </div>

                <label className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5">
                  <span className="text-xs font-medium text-slate-700">
                    Official Federal Holiday
                  </span>
                  <input
                    type="checkbox"
                    checked={form.isHoliday}
                    onChange={(e) =>
                      setForm((prev) => ({
                        ...prev,
                        isHoliday: e.target.checked,
                      }))
                    }
                    className="h-4 w-4 rounded border-slate-300 accent-emerald-600"
                  />
                </label>
              </div>
            </section>

            {/* Meteorological Controls */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="mb-4 flex items-center gap-2">
                <CloudRain className="h-4 w-4 text-slate-500" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Weather Conditions
                </h2>
              </div>

              <div className="space-y-4">
                <div>
                  <label
                    htmlFor="weather-select"
                    className="mb-1 block text-xs font-medium text-slate-600"
                  >
                    Atmospheric State
                  </label>
                  <select
                    id="weather-select"
                    value={form.weather}
                    onChange={(e) =>
                      setForm((prev) => ({ ...prev, weather: e.target.value }))
                    }
                    className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-emerald-500 focus:bg-white focus:outline-none"
                  >
                    {WEATHER_OPTIONS.map((w) => (
                      <option key={w} value={w}>
                        {w}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <label
                      htmlFor="temp-slider"
                      className="inline-flex items-center gap-1.5 font-medium text-slate-600"
                    >
                      <Thermometer className="h-3.5 w-3.5" />
                      Temperature
                    </label>
                    <span className="font-mono font-semibold tabular-nums text-slate-900">
                      {form.tempC.toFixed(1)} °C
                    </span>
                  </div>
                  <input
                    id="temp-slider"
                    type="range"
                    min={0}
                    max={40}
                    step={0.5}
                    value={form.tempC}
                    onChange={(e) =>
                      setForm((prev) => ({
                        ...prev,
                        tempC: Number(e.target.value),
                      }))
                    }
                    className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-emerald-600"
                  />
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <label
                      htmlFor="humidity-slider"
                      className="inline-flex items-center gap-1.5 font-medium text-slate-600"
                    >
                      <Gauge className="h-3.5 w-3.5" />
                      Relative Humidity
                    </label>
                    <span className="font-mono font-semibold tabular-nums text-slate-900">
                      {form.humidityPct}%
                    </span>
                  </div>
                  <input
                    id="humidity-slider"
                    type="range"
                    min={0}
                    max={100}
                    step={1}
                    value={form.humidityPct}
                    onChange={(e) =>
                      setForm((prev) => ({
                        ...prev,
                        humidityPct: Number(e.target.value),
                      }))
                    }
                    className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-emerald-600"
                  />
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <label
                      htmlFor="wind-slider"
                      className="inline-flex items-center gap-1.5 font-medium text-slate-600"
                    >
                      <Wind className="h-3.5 w-3.5" />
                      Wind Speed
                    </label>
                    <span className="font-mono font-semibold tabular-nums text-slate-900">
                      {form.windKmh} km/h
                    </span>
                  </div>
                  <input
                    id="wind-slider"
                    type="range"
                    min={0}
                    max={60}
                    step={1}
                    value={form.windKmh}
                    onChange={(e) =>
                      setForm((prev) => ({
                        ...prev,
                        windKmh: Number(e.target.value),
                      }))
                    }
                    className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-emerald-600"
                  />
                </div>
              </div>
            </section>
          </aside>

          {/* Right Telemetry Workspace */}
          <div className="space-y-5 lg:col-span-8">
            {/* Hero KPI Card */}
            <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Forecasted Hourly Demand
                </span>

                {prediction && (
                  <span
                    className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold ${currentTier.badge}`}
                  >
                    <span
                      className={`h-2 w-2 rounded-full ${currentTier.dot}`}
                    />
                    {prediction.advisory.statusTitle}
                  </span>
                )}
              </div>

              <div className="mt-3 flex items-baseline gap-3">
                <span className="font-mono text-5xl font-bold tracking-tight tabular-nums text-slate-900 sm:text-6xl">
                  {prediction
                    ? prediction.predictedCount.toLocaleString()
                    : "—"}
                </span>
                <span className="text-base font-medium text-slate-500">
                  Bikes / Hour
                </span>
                {loading && (
                  <RefreshCw className="ml-2 h-4 w-4 animate-spin text-slate-400" />
                )}
              </div>

              <p className="mt-1.5 text-sm text-slate-600">
                {prediction
                  ? prediction.advisory.statusDesc
                  : "Waiting for model inference…"}
              </p>

              {/* 4 Metric Chips */}
              <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] font-medium text-slate-500">
                    Test Accuracy (R²)
                  </div>
                  <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-slate-900">
                    {prediction
                      ? `${(prediction.metrics.r2 * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] font-medium text-slate-500">
                    Error Bound (MAE)
                  </div>
                  <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-slate-900">
                    {prediction
                      ? `±${prediction.metrics.mae.toFixed(1)}`
                      : "—"}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] font-medium text-slate-500">
                    vs Historical Mean
                  </div>
                  <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-slate-900">
                    {prediction
                      ? `${prediction.metrics.baselineDiff >= 0 ? "+" : ""}${prediction.metrics.baselineDiff}`
                      : "—"}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] font-medium text-slate-500">
                    Thermal Comfort
                  </div>
                  <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-slate-900">
                    {prediction
                      ? prediction.features.comfortIndex.toFixed(3)
                      : "—"}
                  </div>
                </div>
              </div>
            </section>

            {/* Operational Directive Banner */}
            {prediction && (
              <section
                className={`rounded-2xl border border-slate-200 border-l-4 p-5 shadow-xs ${currentTier.alert}`}
              >
                <div className="flex items-start gap-3">
                  <DirectiveIcon
                    className={`mt-0.5 h-5 w-5 shrink-0 ${currentTier.iconColor}`}
                  />
                  <div>
                    <div className="text-sm font-semibold text-slate-900">
                      {prediction.advisory.directiveTitle}
                    </div>
                    <div className="mt-0.5 text-xs font-medium text-slate-500">
                      {prediction.advisory.dayContext}
                    </div>
                    <p className="mt-2 text-sm leading-relaxed text-slate-700">
                      {prediction.advisory.directiveText}
                    </p>
                  </div>
                </div>
              </section>
            )}

            {/* 24-Hour Interactive Demand Chart */}
            {prediction && (
              <HourlyDemandChart
                data={prediction.hourlyCurve}
                baselineMean={prediction.metrics.baselineMean}
                selectedHour={form.hour}
                onSelectHour={(hr) => setForm((prev) => ({ ...prev, hour: hr }))}
              />
            )}

            {/* Tabbed Pipeline Telemetry & 7-Model Benchmarks */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="mb-4 flex items-center justify-between border-b border-slate-200 pb-3">
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => setActiveTab("telemetry")}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                      activeTab === "telemetry"
                        ? "bg-slate-900 text-white"
                        : "text-slate-600 hover:bg-slate-100"
                    }`}
                  >
                    <Activity className="h-3.5 w-3.5" />
                    Feature Telemetry
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab("benchmarks")}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                      activeTab === "benchmarks"
                        ? "bg-slate-900 text-white"
                        : "text-slate-600 hover:bg-slate-100"
                    }`}
                  >
                    <Gauge className="h-3.5 w-3.5" />
                    7-Model Benchmarks
                  </button>
                </div>
              </div>

              {activeTab === "telemetry" && prediction && (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                    <div className="text-xs text-slate-500">Derived Season</div>
                    <div className="mt-1 font-mono text-sm font-semibold text-slate-900">
                      {prediction.features.seasonLabel}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                    <div className="text-xs text-slate-500">Schedule Type</div>
                    <div className="mt-1 font-mono text-sm font-semibold text-slate-900">
                      {prediction.features.workingday
                        ? "Working Day (Commute Flow)"
                        : "Non-Working / Weekend"}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                    <div className="text-xs text-slate-500">
                      Rush Hour Multiplier
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-slate-900">
                      {prediction.features.isRushHour
                        ? "Active (07–09h / 17–19h Peak)"
                        : "Inactive (Off-Peak)"}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                    <div className="text-xs text-slate-500">
                      Normalized Weather Vector
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-slate-900">
                      T:{prediction.features.normTemp} · H:
                      {prediction.features.normHum} · W:
                      {prediction.features.normWind}
                    </div>
                  </div>
                </div>
              )}

              {activeTab === "benchmarks" && (
                <ModelBenchmarks models={benchmarks} />
              )}
            </section>
          </div>
        </div>
      </main>
    </div>
  );
}
