"""CLI entry point for Module 4 risk analytics."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

from module4_risk.config import (
    DATABASE_PATH,
    FEATURES_CSV,
    HISTORICAL_LOOKBACK_DAYS,
    LIVE_HORIZON,
    PREDICTIONS_1D_DIR,
    PREDICTIONS_5D_DIR,
    RISK_OUTPUT_DIR,
    VAR_CONFIDENCE_LEVELS,
    VAR_NOTIONAL,
)
from module4_risk.confidence_filter import analyze_quintiles, compute_confidence_scores
from module4_risk.live_prediction import generate_live_prediction
from module4_risk.monte_carlo import run_forward_simulation, run_retrospective_simulation, simulate_terminal_returns
from module4_risk.strategy_backtest import run_backtest
from module4_risk.var_calculator import backtest_var, compute_all_var


def _current_price() -> float | None:
    if not DATABASE_PATH.exists():
        return None
    connection = sqlite3.connect(str(DATABASE_PATH))
    try:
        row = connection.execute(
            "SELECT wti_spot FROM daily_prices WHERE wti_spot IS NOT NULL ORDER BY date DESC LIMIT 1"
        ).fetchone()
    finally:
        connection.close()
    return None if row is None else float(row[0])


def _load_prediction_file(predictions_dir: Path, name: str) -> pd.DataFrame:
    file_map = {
        "ensemble": "ensemble_predictions.csv",
        "garch": "garch_predictions.csv",
    }
    frame = pd.read_csv(predictions_dir / file_map[name], parse_dates=["date"])
    return frame.sort_values("date").reset_index(drop=True)


def _latest_daily_inputs(ensemble_df: pd.DataFrame, garch_df: pd.DataFrame, horizon: str) -> tuple[float, float]:
    merged = ensemble_df.merge(garch_df[["date", "garch_vol"]], on="date", how="inner")
    latest = merged.iloc[-1]
    horizon_days = 5 if horizon == "5d" else 1
    predicted_return_daily = float(latest["predicted_return"]) / float(horizon_days)
    garch_vol = float(latest["garch_vol"])
    predicted_vol_daily = garch_vol / (252**0.5) if abs(garch_vol) > 0.2 else garch_vol
    return predicted_return_daily, float(predicted_vol_daily)


def _historical_returns(features_df: pd.DataFrame, horizon: str) -> pd.Series:
    column = "target_return_5d" if horizon == "5d" else "target_return_1d"
    return features_df[column].dropna().tail(HISTORICAL_LOOKBACK_DAYS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 4: Risk Analytics")
    parser.add_argument("--horizon", choices=["1d", "5d", "both"], default="both")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--skip-backtest", action="store_true")
    args = parser.parse_args()

    RISK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    features_df = pd.read_csv(FEATURES_CSV, parse_dates=["date"]).sort_values("date")
    horizons = ["1d", "5d"] if args.horizon == "both" else [args.horizon]

    mc_forward_frames: list[pd.DataFrame] = []
    mc_summary_frames: list[pd.DataFrame] = []

    for horizon in horizons:
        predictions_dir = PREDICTIONS_1D_DIR if horizon == "1d" else PREDICTIONS_5D_DIR
        print(f"\n{'=' * 60}")
        print(f"HORIZON: {horizon}")
        print(f"{'=' * 60}")

        print("\n--- Loading predictions ---")
        ensemble_df = _load_prediction_file(predictions_dir, "ensemble")
        garch_df = _load_prediction_file(predictions_dir, "garch")

        print("\n--- Monte Carlo (forward) ---")
        current_price = _current_price()
        if current_price is None:
            raise ValueError("Could not determine current WTI spot price from the database.")
        forward_paths, forward_summary = run_forward_simulation(ensemble_df, garch_df, current_price, horizon)
        mc_forward_frames.append(forward_paths)
        mc_summary_frames.append(forward_summary)

        print("\n--- Monte Carlo (retrospective) ---")
        retrospective_df = run_retrospective_simulation(ensemble_df, garch_df, horizon)
        retrospective_df.to_csv(RISK_OUTPUT_DIR / f"var_exceedance_detail_{horizon}.csv", index=False)

        print("\n--- VaR / Expected Shortfall ---")
        predicted_return_daily, predicted_vol_daily = _latest_daily_inputs(ensemble_df, garch_df, horizon)
        horizon_days = 5 if horizon == "5d" else 1
        simulated_returns = simulate_terminal_returns(
            predicted_return_daily=predicted_return_daily,
            predicted_vol_daily=predicted_vol_daily,
            horizon_days=horizon_days,
            n_simulations=10_000,
            use_student_t=True,
            student_t_df=5.0,
            random_seed=42,
        )
        var_table = compute_all_var(
            predicted_return=predicted_return_daily,
            predicted_vol_daily=predicted_vol_daily,
            historical_returns=_historical_returns(features_df, horizon),
            simulated_returns=simulated_returns,
            confidence_levels=VAR_CONFIDENCE_LEVELS,
            horizon_days=horizon_days,
            notional=VAR_NOTIONAL,
        )
        var_table.insert(0, "horizon", horizon)
        var_table.to_csv(RISK_OUTPUT_DIR / f"var_estimates_{horizon}.csv", index=False)

        print("\n--- VaR Backtesting ---")
        var_backtest = backtest_var(retrospective_df, VAR_CONFIDENCE_LEVELS)
        var_backtest.insert(0, "horizon", horizon)
        var_backtest.to_csv(RISK_OUTPUT_DIR / f"var_backtest_{horizon}.csv", index=False)

        print("\n--- Confidence Filter ---")
        scored = compute_confidence_scores(ensemble_df, garch_df)
        quintile_analysis = analyze_quintiles(scored)
        quintile_analysis.insert(0, "horizon", horizon)
        quintile_analysis.to_csv(RISK_OUTPUT_DIR / f"confidence_analysis_{horizon}.csv", index=False)
        scored.insert(0, "horizon", horizon)
        scored.to_csv(RISK_OUTPUT_DIR / f"confidence_scored_{horizon}.csv", index=False)

        if not args.skip_backtest:
            print("\n--- Strategy Backtest ---")
            strategy_results, _ = run_backtest(predictions_dir, horizon, RISK_OUTPUT_DIR)
            print(strategy_results.to_string(index=False))

        print(f"\nOK {horizon} analysis complete")

    if mc_forward_frames:
        pd.concat(mc_forward_frames, ignore_index=True).to_csv(RISK_OUTPUT_DIR / "monte_carlo_forward.csv", index=False)
    if mc_summary_frames:
        pd.concat(mc_summary_frames, ignore_index=True).to_csv(RISK_OUTPUT_DIR / "monte_carlo_summary.csv", index=False)

    if args.live:
        print("\n--- Live Prediction ---")
        live_horizon = LIVE_HORIZON if args.horizon == "both" else args.horizon
        live = generate_live_prediction(horizon=live_horizon)
        print(json.dumps(live, indent=2))

    print(f"\n{'=' * 60}")
    print(f"All outputs saved to: {RISK_OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()