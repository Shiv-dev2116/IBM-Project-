"""CLI entry point to run the full data preparation, EDA, and ML training pipeline."""

from src.train import run_full_training_pipeline


def main() -> None:
    """Run training pipeline and print summary metrics to stdout."""
    print("Starting House Price Prediction ML Pipeline...")
    artifacts = run_full_training_pipeline()

    print("\n--- Data Cleaning Summary ---")
    print(f"Train rows: {artifacts['train_report']['final_rows']} (missing after: {artifacts['train_report']['missing_values_after']})")
    print(f"Test rows:  {artifacts['test_report']['final_rows']} (missing after: {artifacts['test_report']['missing_values_after']})")

    print("\n--- Model Comparison (Test Set) ---")
    print(artifacts["comparison"].to_string(index=False))

    print(f"\nBest Performing Model: {artifacts['best_model_name']}")
    print(f"Saved Joblib Model:    {artifacts['model_path']}")
    print(f"Saved Metadata JSON:   {artifacts['metadata_path']}")


if __name__ == "__main__":
    main()
