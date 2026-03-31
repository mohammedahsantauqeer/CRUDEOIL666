"""CLI entry point for Module 3 rolling training and evaluation."""

from __future__ import annotations

import argparse

from module1_data_ingestion.utils.logger import configure_logging
from module1_data_ingestion.utils.logger import get_logger
from module3_models.config import DEFAULT_HORIZON
from module3_models.rolling_window import run_rolling_training


def format_summary(result) -> str:
    """Render a human-readable summary of the Module 3 outputs."""
    comparison = result.model_comparison
    lines = ["=== Module 3: Model Training Complete ===", ""]
    lines.append("Rolling Window Configuration:")
    lines.append(f"  Total folds: {len(result.folds)}")
    lines.append(f"  Total test predictions: {len(result.predictions)}")
    lines.append(f"  Test period: {result.predictions['date'].min().date()} to {result.predictions['date'].max().date()}")
    lines.append("")
    lines.append("Model Comparison:")
    for model_name, row in comparison.iterrows():
        lines.append(
            f"  {model_name:<8} RMSE={row['RMSE']:.6f} MAE={row['MAE']:.6f} R2={row['R2']:.6f} DirAcc={row['Directional_Accuracy']:.4f}"
        )
    lines.append("")
    lines.append("Top 5 Features by SHAP Importance:")
    for _, row in result.shap_importance.head(5).iterrows():
        lines.append(f"  {int(row['rank'])}. {row['feature_name']} (mean |SHAP| = {row['mean_abs_shap']:.6f})")
    lines.append("")
    lines.append(f"Saved to: {result.prediction_dir}")
    lines.append(f"Saved to: {result.model_dir}")
    return "\n".join(lines)


def main() -> None:
    """Run the full Module 3 training pipeline and print a summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", choices=["1d", "5d"], default=DEFAULT_HORIZON, help="Prediction horizon to train.")
    args = parser.parse_args()

    configure_logging()
    logger = get_logger("module3.run_training")
    result = run_rolling_training(lstm_epochs=30, horizon=args.horizon)
    logger.info("Finished Module 3 %s training run with %s predictions.", args.horizon, len(result.predictions))
    print(format_summary(result))


if __name__ == "__main__":
    main()
