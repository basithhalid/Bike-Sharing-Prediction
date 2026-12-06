"use client";

import type { BenchmarkModel } from "@/lib/types";
import { Award } from "lucide-react";

interface ModelBenchmarksProps {
  models: BenchmarkModel[];
}

export function ModelBenchmarks({ models }: ModelBenchmarksProps) {
  if (models.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-200 p-6 text-center text-sm text-slate-500">
        No benchmark metrics found in <code>Results/models/</code>.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {models.map((m, idx) => {
        const isChampion = idx === 0;
        const r2Pct = Math.max(0, Math.min(100, m.R2_test * 100));

        return (
          <div
            key={m.model}
            className={`rounded-xl border p-3.5 transition-colors ${
              isChampion
                ? "border-emerald-200 bg-emerald-50/50"
                : "border-slate-200 bg-slate-50/50"
            }`}
          >
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold text-slate-900">
                  {m.model}
                </span>
                {isChampion && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-semibold text-emerald-800">
                    <Award className="h-3 w-3" />
                    Champion
                  </span>
                )}
              </div>

              <div className="flex items-center gap-4 font-mono text-xs tabular-nums text-slate-600">
                <span>
                  R² <strong className="text-slate-900">{m.R2_test.toFixed(4)}</strong>
                </span>
                <span>
                  CV <strong className="text-slate-900">{m.R2_cv.toFixed(3)}</strong>
                </span>
                <span>
                  MAE <strong className="text-slate-900">{m.MAE.toFixed(2)}</strong>
                </span>
                <span>
                  RMSE <strong className="text-slate-900">{m.RMSE.toFixed(2)}</strong>
                </span>
              </div>
            </div>

            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
              <div
                className={`h-full rounded-full transition-all duration-500 ${
                  isChampion ? "bg-emerald-600" : "bg-slate-600"
                }`}
                style={{ width: `${r2Pct}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
