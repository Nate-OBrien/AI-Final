import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    r2_score,
)

from data_pipeline import DataPipeline
from models import TournamentSuccessNet, MatchupNet, RankingPredictorNet
from helper_functions import ordinal_to_postseason


POSTSEASON_CLASSES = [
    "No Tournament", "R68", "R64", "R32", "S16", "E8", "F4", "2ND", "Champions"
]

SAVED_MODELS_DIR = "saved_models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.should_stop

# Model A: Tournament Success Predictor

# train model
def train_model_a(
    pipeline: DataPipeline,
    epochs: int = 200,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 20,
    cross_validate: bool = True):
   
    print("\n" + "=" * 60)
    print("TRAINING MODEL A: Tournament Success Predictor")
    print("=" * 60)

    df = pipeline.df_engineered
    feature_cols = pipeline.feature_columns
    n_features = len(feature_cols)

    if cross_validate:
        # remove 2020
        cv_results = []
        tourney_years = pipeline.get_tournament_years()

        for train_df, val_df, val_year in pipeline.leave_one_year_out_splits(tourney_years):
            print(f"\n--- CV Fold: Validation Year = {val_year} ---")

            # Create datasets
            train_dataset = pipeline.create_team_season_dataset(train_df, fit_scaler=True)
            val_dataset = pipeline.create_team_season_dataset(val_df, fit_scaler=False)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=len(val_dataset))

            # Class weights
            class_weights = pipeline.get_class_weights(train_df).to(DEVICE)

            # Model
            model = TournamentSuccessNet(input_size=n_features).to(DEVICE)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=10, factor=0.5
            )
            early_stop = EarlyStopping(patience=patience)

            best_val_loss = float("inf")
            best_model_state = None

            for epoch in range(epochs):
                # Train
                model.train()
                train_loss = 0.0
                for features, labels in train_loader:
                    features, labels = features.to(DEVICE), labels.to(DEVICE)
                    optimizer.zero_grad()
                    outputs = model(features)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()

                train_loss /= len(train_loader)

                # Validate
                model.eval()
                with torch.no_grad():
                    val_features, val_labels = next(iter(val_loader))
                    val_features, val_labels = val_features.to(DEVICE), val_labels.to(DEVICE)
                    val_outputs = model(val_features)
                    val_loss = criterion(val_outputs, val_labels).item()
                    val_preds = val_outputs.argmax(dim=1).cpu().numpy()
                    val_true = val_labels.cpu().numpy()

                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = model.state_dict().copy()

                if early_stop(val_loss):
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

                if (epoch + 1) % 50 == 0 or epoch == 0:
                    acc = accuracy_score(val_true, val_preds)
                    print(f"  Epoch {epoch+1:3d}: train_loss={train_loss:.4f} "
                          f"val_loss={val_loss:.4f} val_acc={acc:.3f}")

            # Evaluate best model
            model.load_state_dict(best_model_state)
            model.eval()
            with torch.no_grad():
                val_features, val_labels = next(iter(val_loader))
                val_features, val_labels = val_features.to(DEVICE), val_labels.to(DEVICE)
                val_outputs = model(val_features)
                val_preds = val_outputs.argmax(dim=1).cpu().numpy()
                val_true = val_labels.cpu().numpy()

            acc = accuracy_score(val_true, val_preds)
            f1 = f1_score(val_true, val_preds, average="macro", zero_division=0)
            cv_results.append({
                "year": val_year,
                "accuracy": acc,
                "f1_macro": f1,
                "val_loss": best_val_loss,
            })
            print(f"  Best val_loss={best_val_loss:.4f} acc={acc:.3f} f1={f1:.3f}")

        # Print CV summary
        print("\n--- Cross-Validation Summary ---")
        avg_acc = np.mean([r["accuracy"] for r in cv_results])
        avg_f1 = np.mean([r["f1_macro"] for r in cv_results])
        print(f"Average Accuracy: {avg_acc:.3f}")
        print(f"Average F1 (macro): {avg_f1:.3f}")
        for r in cv_results:
            print(f"  {r['year']}: acc={r['accuracy']:.3f} f1={r['f1_macro']:.3f}")

    # Train final model on all data
    print("\n--- Training Final Model on All Data ---")
    full_train_df = df[df["YEAR"] != 2020].copy()
    train_dataset = pipeline.create_team_season_dataset(full_train_df, fit_scaler=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    class_weights = pipeline.get_class_weights(full_train_df).to(DEVICE)
    model = TournamentSuccessNet(input_size=n_features).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=10, factor=0.5
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for features, labels in train_loader:
            features, labels = features.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}: loss={avg_loss:.4f}")

    # Save model
    ensure_dir(SAVED_MODELS_DIR)
    model_path = os.path.join(SAVED_MODELS_DIR, "model_a_tournament_success.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": n_features,
        "num_classes": 9,
        "scaler_mean": pipeline.scaler.mean_,
        "scaler_scale": pipeline.scaler.scale_,
        "feature_columns": pipeline.feature_columns,
    }, model_path)
    print(f"Model A saved to {model_path}")

    return model


# Model B: Head-to-Head

def train_model_b(
    pipeline: DataPipeline,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 20,
    cross_validate: bool = True,):
   
   # train model
    print("\n" + "=" * 60)
    print("TRAINING MODEL B: Matchup Predictor")
    print("=" * 60)

    df = pipeline.df_engineered
    feature_cols = pipeline.feature_columns
    n_features = len(feature_cols)
    input_size = 2 * n_features + 1  # TeamA + TeamB + seed_diff

    if cross_validate:
        cv_results = []
        tourney_years = pipeline.get_tournament_years()

        for train_df, val_df, val_year in pipeline.leave_one_year_out_splits(tourney_years):
            print(f"\n--- CV Fold: Validation Year = {val_year} ---")

            # Create matchup datasets
            train_tourney = train_df[train_df["TOURNAMENT_DEPTH"] > 0]
            val_tourney = val_df[val_df["TOURNAMENT_DEPTH"] > 0]

            if len(val_tourney) < 4:
                print(f"  Skipping {val_year}: too few tournament teams in validation")
                continue

            try:
                # Fit scaler on all data 
                pipeline.fit_scaler(train_df)
                train_dataset = pipeline.create_matchup_dataset(
                    train_tourney, fit_scaler=False, augment=True
                )
                val_dataset = pipeline.create_matchup_dataset(
                    val_tourney, fit_scaler=False, augment=False
                )
            except ValueError as e:
                print(f"  Skipping {val_year}: {e}")
                continue

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=len(val_dataset))

            # Model
            model = MatchupNet(input_size=input_size).to(DEVICE)
            criterion = nn.BCELoss()
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=10, factor=0.5
            )
            early_stop = EarlyStopping(patience=patience)

            best_val_loss = float("inf")
            best_model_state = None

            for epoch in range(epochs):
                # Train
                model.train()
                train_loss = 0.0
                for features, labels in train_loader:
                    features, labels = features.to(DEVICE), labels.to(DEVICE)
                    optimizer.zero_grad()
                    outputs = model(features).squeeze()
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()

                train_loss /= len(train_loader)

                # Validate
                model.eval()
                with torch.no_grad():
                    val_features, val_labels = next(iter(val_loader))
                    val_features, val_labels = val_features.to(DEVICE), val_labels.to(DEVICE)
                    val_outputs = model(val_features).squeeze()
                    val_loss = criterion(val_outputs, val_labels).item()

                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = model.state_dict().copy()

                if early_stop(val_loss):
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

                if (epoch + 1) % 50 == 0 or epoch == 0:
                    preds = (val_outputs.cpu().numpy() > 0.5).astype(int)
                    true = val_labels.cpu().numpy().astype(int)
                    acc = accuracy_score(true, preds)
                    print(f"  Epoch {epoch+1:3d}: train_loss={train_loss:.4f} "
                          f"val_loss={val_loss:.4f} val_acc={acc:.3f}")

            # Evaluate
            model.load_state_dict(best_model_state)
            model.eval()
            with torch.no_grad():
                val_features, val_labels = next(iter(val_loader))
                val_features, val_labels = val_features.to(DEVICE), val_labels.to(DEVICE)
                val_outputs = model(val_features).squeeze()
                val_preds_prob = val_outputs.cpu().numpy()
                val_preds = (val_preds_prob > 0.5).astype(int)
                val_true = val_labels.cpu().numpy().astype(int)

            acc = accuracy_score(val_true, val_preds)
            try:
                auc = roc_auc_score(val_true, val_preds_prob)
            except ValueError:
                auc = 0.0
            cv_results.append({
                "year": val_year,
                "accuracy": acc,
                "auc_roc": auc,
                "val_loss": best_val_loss,
            })
            print(f"  Best val_loss={best_val_loss:.4f} acc={acc:.3f} AUC={auc:.3f}")

        # CV summary
        if cv_results:
            print("\n--- Cross-Validation Summary ---")
            avg_acc = np.mean([r["accuracy"] for r in cv_results])
            avg_auc = np.mean([r["auc_roc"] for r in cv_results])
            print(f"Average Accuracy: {avg_acc:.3f}")
            print(f"Average AUC-ROC: {avg_auc:.3f}")

    # Train final model on all data
    print("\n--- Training Final Model on All Data ---")
    full_train_df = df[df["YEAR"] != 2020].copy()
    full_tourney = full_train_df[full_train_df["TOURNAMENT_DEPTH"] > 0]

    pipeline.fit_scaler(full_train_df)
    train_dataset = pipeline.create_matchup_dataset(
        full_tourney, fit_scaler=False, augment=True
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = MatchupNet(input_size=input_size).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=10, factor=0.5
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for features, labels in train_loader:
            features, labels = features.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(features).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}: loss={avg_loss:.4f}")

    # Save
    ensure_dir(SAVED_MODELS_DIR)
    model_path = os.path.join(SAVED_MODELS_DIR, "model_b_matchup.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": input_size,
        "scaler_mean": pipeline.scaler.mean_,
        "scaler_scale": pipeline.scaler.scale_,
        "feature_columns": pipeline.feature_columns,
    }, model_path)
    print(f"Model B saved to {model_path}")

    return model


# Model C: Future Ranking Predictor

def train_model_c(
    pipeline: DataPipeline,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 25,
    window_size: int = 3,):
    
    # train model
    print("\n" + "=" * 60)
    print("TRAINING MODEL C: Future Ranking Predictor")
    print("=" * 60)

    df = pipeline.df_engineered
    feature_cols = pipeline.feature_columns
    n_features = len(feature_cols)
    input_size = window_size * n_features

    # Fit scaler on all data (including 2020 for trends)
    pipeline.fit_scaler(df)

    # Create full ranking dataset
    try:
        full_dataset = pipeline.create_ranking_dataset(
            df, window_size=window_size, fit_scaler=False
        )
    except ValueError as e:
        print(f"ERROR: {e}")
        print("Cannot train Model C without multi-year data.")
        return None

    output_size = full_dataset.targets.shape[1]
    target_names = full_dataset.target_names

    # Simple train/test split: hold out last 20% of samples
    n_total = len(full_dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=n_val)

    print(f"Training samples: {n_train}, Validation samples: {n_val}")
    print(f"Input size: {input_size}, Output size: {output_size}")
    print(f"Targets: {target_names}")

    # Model
    model = RankingPredictorNet(input_size=input_size, output_size=output_size).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=10, factor=0.5
    )
    early_stop = EarlyStopping(patience=patience)

    best_val_loss = float("inf")
    best_model_state = None

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validate
        model.eval()
        with torch.no_grad():
            val_inputs, val_targets = next(iter(val_loader))
            val_inputs, val_targets = val_inputs.to(DEVICE), val_targets.to(DEVICE)
            val_outputs = model(val_inputs)
            val_loss = criterion(val_outputs, val_targets).item()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()

        if early_stop(val_loss):
            print(f"  Early stopping at epoch {epoch + 1}")
            break

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

    # Evaluate best model
    model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        val_inputs, val_targets = next(iter(val_loader))
        val_inputs, val_targets = val_inputs.to(DEVICE), val_targets.to(DEVICE)
        val_outputs = model(val_inputs)
        val_preds = val_outputs.cpu().numpy()
        val_true = val_targets.cpu().numpy()

    # Per-target metrics
    print(f"\n--- Model C Evaluation ---")
    print(f"Best validation MSE: {best_val_loss:.4f}")
    for i, name in enumerate(target_names):
        mae = mean_absolute_error(val_true[:, i], val_preds[:, i])
        r2 = r2_score(val_true[:, i], val_preds[:, i])
        print(f"  {name}: MAE={mae:.4f} R²={r2:.3f}")

    # Save
    ensure_dir(SAVED_MODELS_DIR)
    model_path = os.path.join(SAVED_MODELS_DIR, "model_c_ranking.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": input_size,
        "output_size": output_size,
        "window_size": window_size,
        "target_names": target_names,
        "scaler_mean": pipeline.scaler.mean_,
        "scaler_scale": pipeline.scaler.scale_,
        "feature_columns": pipeline.feature_columns,
    }, model_path)
    print(f"Model C saved to {model_path}")

    return model


# commands

def main():
    parser = argparse.ArgumentParser(
        description="Train March Madness prediction models"
    )
    parser.add_argument(
        "--model",
        choices=["a", "b", "c", "all"],
        default="all",
        help="Which model to train (a=tournament, b=matchup, c=ranking, all=all three)",
    )
    parser.add_argument("--epochs", type=int, default=200, help="Max epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument(
        "--no-cv", action="store_true", help="Skip cross-validation"
    )
    parser.add_argument(
        "--data-path", type=str, default=None,
        help="Path to downloaded dataset directory"
    )

    args = parser.parse_args()

    # Initialize pipeline
    print("Initializing data pipeline...")
    pipeline = DataPipeline(dataset_path=args.data_path)
    pipeline.load_and_prepare()

    start_time = time.time()

    if args.model in ("a", "all"):
        train_model_a(
            pipeline,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            cross_validate=not args.no_cv,
        )

    if args.model in ("b", "all"):
        train_model_b(
            pipeline,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            cross_validate=not args.no_cv,
        )

    if args.model in ("c", "all"):
        train_model_c(
            pipeline,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
        )

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"Training complete in {elapsed:.1f}s")
    print(f"Models saved to {SAVED_MODELS_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
