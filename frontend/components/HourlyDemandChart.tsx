"use client";

import type { HourlyPoint } from "@/lib/types";

interface HourlyDemandChartProps {
  data: HourlyPoint[];
  baselineMean: number;
  selectedHour: number;
  onSelectHour: (hour: number) => void;
}

export function HourlyDemandChart({
  data,
  baselineMean,
  selectedHour,
  onSelectHour,
}: HourlyDemandChartProps) {
  const maxCount = Math.max(...data.map((d) => d.count), baselineMean, 100);
  const yCeiling = Math.ceil(maxCount / 50) * 50;
  const baselinePct = Math.min(100, (baselineMean / yCeiling) * 100);

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold tracking-tight text-slate-900">
            24-Hour Demand Curve
          </h2>
          <p className="text-xs text-slate-500">
            Click any hour bar to inspect its forecast · Shaded bands indicate rush windows
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs bg-emerald-600" />
            Selected ({String(selectedHour).padStart(2, "0")}:00)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs bg-amber-400/80" />
            Rush Window
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-3 border-t border-dashed border-slate-400" />
            Mean ({baselineMean})
          </span>
        </div>
      </div>

      <div className="relative h-56 w-full select-none pt-4">
        {/* Historical mean reference line */}
        <div
          className="pointer-events-none absolute inset-x-0 z-10 border-t border-dashed border-slate-400/80"
          style={{ bottom: `calc(${baselinePct}% * 0.82 + 24px)` }}
        >
          <span className="absolute -top-4 right-0 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
            avg {baselineMean}
          </span>
        </div>

        {/* Bars */}
        <div className="flex h-full items-end gap-1 pb-6">
          {data.map((point) => {
            const heightPct = Math.max(3, (point.count / yCeiling) * 100);
            const isSelected = point.hour === selectedHour;

            let barColor = "bg-slate-300 hover:bg-slate-400";
            if (isSelected) {
              barColor = "bg-emerald-600 shadow-sm ring-2 ring-emerald-200";
            } else if (point.isRushHour) {
              barColor = "bg-amber-400/80 hover:bg-amber-500";
            } else {
              barColor = "bg-slate-300 hover:bg-slate-500";
            }

            return (
              <button
                key={point.hour}
                type="button"
                onClick={() => onSelectHour(point.hour)}
                title={`${point.label} — ${point.count} bikes/hr`}
                aria-label={`Hour ${point.label}: ${point.count} bikes per hour`}
                className="group relative flex h-full flex-1 flex-col items-center justify-end focus:outline-none"
              >
                {/* Hover / Selected value tooltip */}
                <span
                  className={`pointer-events-none mb-1 font-mono text-[10px] tabular-nums transition-opacity ${
                    isSelected
                      ? "font-semibold text-emerald-700 opacity-100"
                      : "text-slate-600 opacity-0 group-hover:opacity-100"
                  }`}
                >
                  {point.count}
                </span>

                <div
                  className={`w-full rounded-t-md transition-all duration-200 ${barColor}`}
                  style={{ height: `${heightPct * 0.82}%` }}
                />

                <span
                  className={`absolute -bottom-5 font-mono text-[10px] tabular-nums ${
                    isSelected
                      ? "font-bold text-emerald-700"
                      : point.hour % 3 === 0
                        ? "text-slate-500"
                        : "text-transparent sm:text-slate-300"
                  }`}
                >
                  {String(point.hour).padStart(2, "0")}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
