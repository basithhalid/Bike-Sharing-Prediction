export interface PredictRequest {
  month: string;
  dayOfWeek: string;
  isHoliday: boolean;
  hour: number;
  tempC: number;
  humidityPct: number;
  windKmh: number;
  weather: string;
}

export interface HourlyPoint {
  hour: number;
  label: string;
  count: number;
  isCurrent: boolean;
  isRushHour: boolean;
}

export interface PredictResponse {
  predictedCount: number;
  advisory: {
    tier: "surge" | "steady" | "offpeak";
    statusTitle: string;
    statusDesc: string;
    directiveTitle: string;
    directiveText: string;
    dayContext: string;
  };
  metrics: {
    r2: number;
    mae: number;
    rmse: number;
    baselineDiff: number;
    baselineMean: number;
    engine: string;
  };
  features: {
    seasonLabel: string;
    workingday: boolean;
    isWeekend: boolean;
    isRushHour: boolean;
    comfortIndex: number;
    normTemp: number;
    normHum: number;
    normWind: number;
  };
  hourlyCurve: HourlyPoint[];
}

export interface BenchmarkModel {
  model: string;
  MAE: number;
  RMSE: number;
  R2_test: number;
  R2_cv: number;
}

export const MONTHS = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
] as const;

export const WEEKDAYS = [
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
  "Sunday",
] as const;

export const WEATHER_OPTIONS = [
  "Clear / Partly Cloudy",
  "Mist / Overcast",
  "Light Rain / Light Snow",
  "Heavy Rain / Storm / Fog",
] as const;

export const SCENARIO_PRESETS: { label: string; values: PredictRequest }[] = [
  {
    label: "Morning Rush",
    values: {
      month: "October",
      dayOfWeek: "Tuesday",
      isHoliday: false,
      hour: 8,
      tempC: 19,
      humidityPct: 52,
      windKmh: 11,
      weather: "Clear / Partly Cloudy",
    },
  },
  {
    label: "Evening Commute",
    values: {
      month: "September",
      dayOfWeek: "Thursday",
      isHoliday: false,
      hour: 18,
      tempC: 24,
      humidityPct: 45,
      windKmh: 10,
      weather: "Clear / Partly Cloudy",
    },
  },
  {
    label: "Weekend Leisure",
    values: {
      month: "June",
      dayOfWeek: "Saturday",
      isHoliday: false,
      hour: 14,
      tempC: 27,
      humidityPct: 48,
      windKmh: 14,
      weather: "Clear / Partly Cloudy",
    },
  },
  {
    label: "Stormy Off-Peak",
    values: {
      month: "January",
      dayOfWeek: "Wednesday",
      isHoliday: false,
      hour: 3,
      tempC: 4,
      humidityPct: 88,
      windKmh: 28,
      weather: "Light Rain / Light Snow",
    },
  },
];
