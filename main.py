import argparse
import os
import sys
import time

from data_pipeline import DataPipeline
from train import train_model_a, train_model_b, train_model_c
from predict import predict_success, predict_bracket, predict_future


SAVED_MODELS_DIR = "saved_models"

def check_models_exist() -> bool:
    """Check if all three trained models are saved to disk."""
    models = [
        "model_a_tournament_success.pt",
        "model_b_matchup.pt",
        "model_c_ranking.pt",
    ]
    return all(
        os.path.exists(os.path.join(SAVED_MODELS_DIR, m)) for m in models
    )


def main():
    parser = argparse.ArgumentParser(
        description="March Madness Neural Network Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              # Full pipeline (skips training if models exist)
  python main.py --train-only                 # Train all models
  python main.py --force-retrain              # Force retrain even if models exist
  python main.py --predict-only --year 2025   # Predict 2025 tournament
  python main.py --year 2025 --sims 10000     # Monte Carlo bracket
  python main.py --predict-only --future --team "Duke"  # Future prediction
        """,
    )

    # Mode flags
    parser.add_argument(
        "--train-only", action="store_true", help="Only train models"
    )
    parser.add_argument(
        "--predict-only", action="store_true", help="Only run predictions"
    )
    parser.add_argument(
        "--force-retrain", action="store_true",
        help="Retrain models even if saved_models/ already has weights"
    )

    # Training options
    parser.add_argument("--epochs", type=int, default=200, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--no-cv", action="store_true", help="Skip cross-validation during training"
    )

    # Prediction options
    parser.add_argument("--year", type=int, default=2025, help="Prediction year")
    parser.add_argument("--sims", type=int, default=0, help="Monte Carlo simulations")
    parser.add_argument("--temperature", type=float, default=1.0, help="Upset temperature")
    parser.add_argument(
        "--deterministic", action="store_true", help="Pick favorites only"
    )

    # Future prediction
    parser.add_argument(
        "--future", action="store_true", help="Run future ranking predictions"
    )
    parser.add_argument("--team", type=str, default=None, help="Team for future prediction")

    # Data
    parser.add_argument("--data-path", type=str, default=None, help="Dataset path")
    args = parser.parse_args()

    print("=" * 60)
    print(" MARCH MADNESS NEURAL NETWORK PREDICTION SYSTEM")
    print("=" * 60)
    print(f"  Year: {args.year}")
    print(f"  Mode: {'Train Only' if args.train_only else 'Predict Only' if args.predict_only else 'Full Pipeline'}")
    print()

    start_time = time.time()

    print(" Loading dataset...")
    pipeline = DataPipeline(dataset_path=args.data_path)
    pipeline.load_and_prepare()

    if not args.predict_only:
        models_ready = check_models_exist()

        if models_ready and not args.force_retrain:
            print("\n Trained models found in saved_models/ — skipping training.")
            print("   Run with --force-retrain to retrain from scratch.\n")
        else:
            if args.force_retrain and models_ready:
                print("\n --force-retrain specified — retraining from scratch...")
            else:
                print("\n No saved models found — training neural networks...")

            train_model_a(
                pipeline,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                cross_validate=not args.no_cv,
            )

            train_model_b(
                pipeline,
                epochs=args.epochs,
                batch_size=min(args.batch_size, 32),
                lr=args.lr,
                cross_validate=not args.no_cv,
            )

            train_model_c(
                pipeline,
                epochs=args.epochs,
                batch_size=min(args.batch_size, 32),
                lr=args.lr,
            )

    if not args.train_only:
        if not check_models_exist():
            print("\n❌ ERROR: Trained models not found in saved_models/")
            print("  Run training first: python main.py --train-only")
            sys.exit(1)

        print("\n Running predictions...")

        # Tournament success prediction
        predict_success(pipeline, args.year)

        # Bracket simulation
        predict_bracket(
            pipeline,
            args.year,
            n_sims=args.sims,
            temperature=args.temperature,
            deterministic=args.deterministic,
        )

        # Future predictions
        if args.future or args.team:
            predict_future(
                pipeline,
                team_name=args.team,
                predict_all=args.future and not args.team,
            )

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f" Complete in {elapsed:.1f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()