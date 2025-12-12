import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor


@dataclass
class ForecastResult:
    history: pd.Series
    past_predictions: pd.Series
    current_year_predictions: pd.Series
    future_predictions: pd.Series


class AirQualityForecaster:
    """Simple, efficient monthly forecaster using LightGBM and lag features.

    Expected input: CSV with a date column and either an `AQI` column or pollutant columns
    which will be combined into a single `AQI` (mean of AQI_* columns if present).
    """

    def __init__(self, date_col: str = "date", target_col: str = "AQI"):
        self.date_col = date_col
        self.target_col = target_col
        self.model = None
        self.pollutant_cols = []
        self.full_df = None

    def load(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        if self.date_col not in df.columns:
            for alt in ["Date", "date", "datetime"]:
                if alt in df.columns:
                    df = df.rename(columns={alt: self.date_col})
                    break
        df[self.date_col] = pd.to_datetime(df[self.date_col].astype(str).str.strip(), errors="coerce")
        df = df.dropna(subset=[self.date_col])
        df = df.sort_values(self.date_col)

        pollutant_keys = ("co2", "no2", "so2", "pm2", "pm25", "ozone", "o3", "methane", "h2s", "nh3", "nh4", "acetone", "toulene", "lpg", "clorine")
        pollutant_cols = [c for c in df.columns if any(k in c.lower() for k in pollutant_keys) and "(ppm)" in c.lower()]
        if not pollutant_cols:
            pollutant_cols = [c for c in df.columns if any(k in c.lower() for k in pollutant_keys)]
        
        if self.target_col not in df.columns:
            aqi_cols = [c for c in df.columns if c.lower().startswith("aqi_")]
            if aqi_cols:
                df[self.target_col] = df[aqi_cols].mean(axis=1)
            elif pollutant_cols:
                df[self.target_col] = df[pollutant_cols].mean(axis=1)
            else:
                raise ValueError(f"No target '{self.target_col}' found and no AQI_*/pollutant columns present in {csv_path}.)")

        self.pollutant_cols = pollutant_cols
        
        cols_to_keep = [self.date_col, self.target_col] + pollutant_cols
        cols_to_keep = [c for c in cols_to_keep if c in df.columns]
        df = df[cols_to_keep].copy()
        
        for col in pollutant_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df = df.set_index(self.date_col).resample("ME").mean()
        df = df.dropna(subset=[self.target_col])
        return df

    def _make_features(self, s: pd.Series, lags=12):
        df = pd.DataFrame({"y": s})
        for lag in range(1, lags + 1):
            df[f"lag_{lag}"] = df["y"].shift(lag)
        df["rolling_3"] = df["y"].rolling(3).mean()
        df["rolling_6"] = df["y"].rolling(6).mean()
        df["rolling_12"] = df["y"].rolling(12).mean()
        df["month"] = df.index.month
        df["year"] = df.index.year
        df["trend"] = range(len(df))
        df = df.dropna()
        return df

    def train(self, series: pd.Series):
        df = self._make_features(series)
        X = df.drop(columns=["y"])
        y = df["y"].values

        tscv = TimeSeriesSplit(n_splits=3)
        best_model = None
        best_score = float("inf")

        model = LGBMRegressor(n_estimators=1000, learning_rate=0.05, num_leaves=31)
        model.fit(X, y)
        self.model = model
        return model

    def predict_future(self, series: pd.Series, months_ahead: int = 60) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        s = series.copy()
        preds = []
        last_12_values = list(s.tail(12).values)
        if len(last_12_values) < 12:
            last_12_values = list(s.values) * (12 // len(s) + 1)
            last_12_values = last_12_values[:12]
        
        rolling_3_window = list(s.tail(3).values)
        rolling_6_window = list(s.tail(6).values)
        rolling_12_window = list(s.tail(12).values)
        
        base_trend = len(s)
        last_date = s.index[-1]
        
        if len(s) >= 6:
            historical_mean = s.mean()
            historical_std = s.std() if s.std() > 0 else 1.0
            x_vals = np.arange(len(s))
            if len(x_vals) > 1 and np.var(x_vals) > 0:
                trend_slope = np.polyfit(x_vals, s.values, 1)[0]
            else:
                trend_slope = 0.0
            monthly_pattern = {}
            if len(s) >= 12:
                for month in range(1, 13):
                    month_data = s[s.index.month == month]
                    if len(month_data) > 0:
                        monthly_pattern[month] = month_data.mean() - historical_mean
        else:
            historical_mean = s.iloc[-1]
            historical_std = abs(s.iloc[-1] - s.iloc[0]) if len(s) > 1 else 1.0
            trend_slope = 0.0
            monthly_pattern = {}
        
        for i in range(months_ahead):
            next_date = last_date + pd.DateOffset(months=i+1)
            
            feat = {}
            for lag in range(1, 13):
                if lag <= len(last_12_values):
                    feat[f"lag_{lag}"] = last_12_values[-lag]
                else:
                    feat[f"lag_{lag}"] = last_12_values[0] if last_12_values else s.iloc[0]
            
            if len(rolling_3_window) >= 3:
                feat["rolling_3"] = np.mean(rolling_3_window[-3:])
            else:
                feat["rolling_3"] = np.mean(rolling_3_window) if rolling_3_window else s.iloc[-1]
            
            if len(rolling_6_window) >= 6:
                feat["rolling_6"] = np.mean(rolling_6_window[-6:])
            else:
                feat["rolling_6"] = np.mean(rolling_6_window) if rolling_6_window else s.iloc[-1]
            
            if len(rolling_12_window) >= 12:
                feat["rolling_12"] = np.mean(rolling_12_window[-12:])
            else:
                feat["rolling_12"] = np.mean(rolling_12_window) if rolling_12_window else s.iloc[-1]
            
            feat["month"] = next_date.month
            feat["year"] = next_date.year
            feat["trend"] = base_trend + i + 1
            
            feature_order = [f"lag_{lag}" for lag in range(1, 13)] + ["rolling_3", "rolling_6", "rolling_12", "month", "year", "trend"]
            Xpred = pd.DataFrame([feat])[feature_order]
            yhat = self.model.predict(Xpred)[0]
            
            trend_adjustment = trend_slope * (i + 1)
            seasonal_adjustment = monthly_pattern.get(next_date.month, 0.0)
            yhat = yhat + 0.3 * trend_adjustment + 0.2 * seasonal_adjustment
            
            last_12_values.append(yhat)
            if len(last_12_values) > 12:
                last_12_values.pop(0)
            
            rolling_3_window.append(yhat)
            if len(rolling_3_window) > 3:
                rolling_3_window.pop(0)
            
            rolling_6_window.append(yhat)
            if len(rolling_6_window) > 6:
                rolling_6_window.pop(0)
            
            rolling_12_window.append(yhat)
            if len(rolling_12_window) > 12:
                rolling_12_window.pop(0)
            
            preds.append((next_date, yhat))
        
        idx = pd.DatetimeIndex([p[0] for p in preds])
        vals = [p[1] for p in preds]
        return pd.Series(data=vals, index=idx)

    def backtest_past(self, series: pd.Series, years: int = 5) -> pd.Series:
        end = series.index[-1]
        start = end - pd.DateOffset(years=years)
        preds = []
        for dt in pd.date_range(start=start + pd.offsets.MonthEnd(0), end=end, freq="M"):
            train_series = series[series.index < dt]
            if len(train_series) < 24:
                continue
            self.train(train_series)
            future = self.predict_future(train_series, months_ahead=1)
            preds.append((dt, future.iloc[0]))
        if not preds:
            return pd.Series(dtype=float)
        idx = pd.DatetimeIndex([p[0] for p in preds])
        vals = [p[1] for p in preds]
        return pd.Series(data=vals, index=idx)

    def predict_for_periods(self, csv_path: str, past_years: int = 5, future_years: int = 5) -> ForecastResult:
        df = self.load(csv_path)
        series = df[self.target_col]
        self.full_df = df
        self.train(series)

        future_months = future_years * 12
        future = self.predict_future(series, months_ahead=future_months)

        past_preds = self.backtest_past(series, years=past_years)

        current_year = pd.Timestamp.now().year
        cy_start = pd.Timestamp(year=current_year, month=1, day=1) + pd.offsets.MonthEnd(0)
        months_to_predict = []
        last_month = series.index[-1]
        target_months = pd.date_range(start=cy_start, end=pd.Timestamp(year=current_year, month=12, day=31), freq="M")
        cur_series = series.copy()
        cy_preds = {}
        for m in target_months:
            if m <= last_month:
                cy_preds[m] = series.get(m, np.nan)
            else:
                p = self.predict_future(cur_series, months_ahead=1)
                val = p.iloc[0]
                cy_preds[p.index[0]] = val
                cur_series.loc[p.index[0]] = val

        return ForecastResult(history=series, past_predictions=past_preds, current_year_predictions=pd.Series(cy_preds), future_predictions=future)
