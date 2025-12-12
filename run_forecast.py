import os
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    sns.set(style="whitegrid")
except ImportError:
    pass

from src.air_quality_forecaster import AirQualityForecaster


def generate_sample_csv(path: Path, years: int = 10):
    rng = pd.date_range(end=pd.Timestamp.today(), periods=years * 12, freq="M")
    np.random.seed(42)
    data = pd.DataFrame({
        "date": rng,
        "CO2": np.random.uniform(400, 600, size=len(rng)),
        "NO2": np.random.uniform(0.01, 0.2, size=len(rng)),
        "SO2": np.random.uniform(0.01, 0.5, size=len(rng)),
    })
    data["AQI"] = (data["CO2"]/10 + data["NO2"]*300 + data["SO2"]*200).round(2)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return path


def calculate_pollutant_contributions(forecaster, csv_path: str) -> dict:
    """Calculate percentage contribution of each pollutant to AQI for the latest month."""
    df = pd.read_csv(csv_path)
    date_col = forecaster.date_col
    if date_col not in df.columns:
        for alt in ["Date", "date", "datetime"]:
            if alt in df.columns:
                df = df.rename(columns={alt: date_col})
                break
    
    df[date_col] = pd.to_datetime(df[date_col].astype(str).str.strip(), errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col)

    pollutant_cols = forecaster.pollutant_cols
    if not pollutant_cols:
        pollutant_keys = ("co2", "no2", "so2", "pm2", "pm25", "ozone", "o3", "methane", "h2s", "nh3", "nh4", "acetone", "toulene", "lpg", "clorine")
        pollutant_cols = [c for c in df.columns if any(k in c.lower() for k in pollutant_keys) and "(ppm)" in c.lower()]
        if not pollutant_cols:
            pollutant_cols = [c for c in df.columns if any(k in c.lower() for k in pollutant_keys)]

    for col in pollutant_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    numeric_cols = [c for c in pollutant_cols if c in df.columns]
    if not numeric_cols:
        return {}
    
    try:
        df_monthly = df.set_index(date_col)[numeric_cols].resample("ME").mean()
    except:
        try:
            df_monthly = df.set_index(date_col)[numeric_cols].resample("M").mean()
        except:
            return {}
    
    if df_monthly.empty:
        return {}
    
    latest_data = df_monthly.iloc[-1]
    
    available_pollutants = [col for col in numeric_cols if col in latest_data.index and pd.notna(latest_data[col])]
    
    if not available_pollutants:
        return {}
    
    # Get pollutant values for latest month
    pollutant_values = {}
    for col in available_pollutants:
        val = float(latest_data[col])
        if val > 0:
            pollutant_values[col] = val
    
    if not pollutant_values:
        return {}
    
    # Calculate contributions
    total = sum(pollutant_values.values())
    if total == 0:
        return {}
    
    contributions = {k: (v / total) * 100 for k, v in pollutant_values.items()}
    
    # Sorting by Contribution
    sorted_contributions = dict(sorted(contributions.items(), key=lambda x: x[1], reverse=True)[:5])
    
    return sorted_contributions


def plot_pollutant_contributions(contributions: dict, out_dir: Path):
    """Create a bar chart showing pollutant contributions to AQI."""
    if not contributions:
        return None
    
    plt.figure(figsize=(10, 6))
    
    labels = []
    for col in contributions.keys():
        label = col.replace("(PPM)", "").replace("(ppm)", "").strip()
        if not label.endswith("(PPM)"):
            label += " (PPM)"
        labels.append(label)
    
    values = list(contributions.values())
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(values)))
    
    bars = plt.bar(labels, values, color=colors, edgecolor='black', linewidth=1.2)
    
    # Label Values
    for bar, val in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xlabel('Pollutants', fontsize=12, fontweight='bold')
    plt.ylabel('Percent Contribution', fontsize=12, fontweight='bold')
    plt.title('Pollutant Contribution to Custom AQI (Latest Month)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, max(values) * 1.15)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    fig_path = out_dir / "pollutant_contributions.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return fig_path


def plot_and_save(result, out_dir: Path, forecaster=None, csv_path=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 6))

    # History Dataset
    result.history.plot(label="History", color="black")

    # Past Year Predictions
    if not result.past_predictions.empty:
        result.past_predictions.plot(label="Past (backtest) Predictions", linestyle="--", color="orange")

    # Current Year Predictions
    if not result.current_year_predictions.empty:
        result.current_year_predictions.plot(label="Current Year Predictions", linestyle="-.", color="green")

    # Upcoming Prediction
    if not result.future_predictions.empty:
        result.future_predictions.plot(label="Future Predictions (next years)", linestyle=":", color="red")

    plt.xlabel("Date")
    plt.ylabel("AQI (proxy)")
    plt.title("Air Quality Forecast")
    plt.legend()
    plt.tight_layout()
    fig_path = out_dir / "forecast.png"
    plt.savefig(fig_path)
    plt.close()
    
    # Saving the file as CSV
    result.history.to_csv(out_dir / "history.csv")
    result.past_predictions.to_csv(out_dir / "past_predictions.csv")
    result.current_year_predictions.to_csv(out_dir / "current_year_predictions.csv")
    result.future_predictions.to_csv(out_dir / "future_predictions.csv")
    
    # Pollutant Percentage Contribution Chart
    if forecaster and csv_path:
        contributions = calculate_pollutant_contributions(forecaster, csv_path)
        if contributions:
            contrib_path = plot_pollutant_contributions(contributions, out_dir)
            if contrib_path:
                print(f"Saved pollutant contributions chart to: {contrib_path}")
    
    return fig_path


def main():
    parser = argparse.ArgumentParser(description="Run air quality forecasting")
    parser.add_argument("--csv", type=str, help="Path to input CSV (date + AQI or pollutant cols)")
    parser.add_argument("--out", type=str, default="outputs", help="Output folder")
    parser.add_argument("--past-years", type=int, default=5)
    parser.add_argument("--future-years", type=int, default=5)
    args = parser.parse_args()

    csv_path = args.csv
    if not csv_path:
        csv_path = generate_sample_csv(Path("data/sample_aqi.csv"))
    else:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file {csv_path} not found")

    forecaster = AirQualityForecaster(date_col="date", target_col="AQI")
    print(f"Loading data from {csv_path}")
    result = forecaster.predict_for_periods(str(csv_path), past_years=args.past_years, future_years=args.future_years)

    out_dir = Path(args.out)
    fig = plot_and_save(result, out_dir, forecaster=forecaster, csv_path=str(csv_path))
    print(f"Saved forecast image to: {fig}")
    print(f"Saved CSVs to: {out_dir}")


if __name__ == "__main__":
    main()
