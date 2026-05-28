"""
Usage:
    python predict.py --mode success --year 2025
    python predict.py --mode bracket --year 2025
    python predict.py --mode bracket --year 2025 --sims 10000
    python predict.py --mode future --team "Duke"
    python predict.py --mode future --all
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from data_pipeline import DataPipeline, get_engineered_feature_columns
from models import TournamentSuccessNet, MatchupNet, RankingPredictorNet
from bracket_simulator import (
    BracketSimulator,
    BracketTeam,
    format_bracket_results,
    format_monte_carlo_results,
)
from helper_functions import ordinal_to_postseason

# constants

SAVED_MODELS_DIR = "saved_models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load models

def load_model_a(model_path: str = None):
    """Load trained Model A and its scaler."""
    if model_path is None:
        model_path = os.path.join(SAVED_MODELS_DIR, "model_a_tournament_success.pt")

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model = TournamentSuccessNet(
        input_size=checkpoint["input_size"],
        num_classes=checkpoint.get("num_classes", 9),
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = checkpoint["scaler_mean"]
    scaler.scale_ = checkpoint["scaler_scale"]
    scaler.n_features_in_ = len(checkpoint["scaler_mean"])

    return model, scaler, checkpoint["feature_columns"]


def load_model_b(model_path: str = None):
    """Load trained Model B and its scaler."""
    if model_path is None:
        model_path = os.path.join(SAVED_MODELS_DIR, "model_b_matchup.pt")

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model = MatchupNet(input_size=checkpoint["input_size"]).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = checkpoint["scaler_mean"]
    scaler.scale_ = checkpoint["scaler_scale"]
    scaler.n_features_in_ = len(checkpoint["scaler_mean"])

    return model, scaler, checkpoint["feature_columns"]


def load_model_c(model_path: str = None):
    """Load trained Model C and its scaler."""
    if model_path is None:
        model_path = os.path.join(SAVED_MODELS_DIR, "model_c_ranking.pt")

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model = RankingPredictorNet(
        input_size=checkpoint["input_size"],
        output_size=checkpoint["output_size"],
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = checkpoint["scaler_mean"]
    scaler.scale_ = checkpoint["scaler_scale"]
    scaler.n_features_in_ = len(checkpoint["scaler_mean"])

    return model, scaler, checkpoint


# differing prediction modes

def predict_success(pipeline: DataPipeline, year: int):
    # show teams that will make march madness and how far they go
    
    print(f"\n{'='*60}")
    print(f"TOURNAMENT SUCCESS PREDICTIONS — {year}")
    print(f"{'='*60}")

    model, scaler, feature_columns = load_model_a()
    df = pipeline.df_engineered

    year_df = df[df["YEAR"] == year].copy()
    if len(year_df) == 0:
        print(f"No data found for year {year}")
        return

    # Get features
    features = year_df[feature_columns].values.astype(np.float32)
    features_scaled = scaler.transform(features)
    features_tensor = torch.FloatTensor(features_scaled).to(DEVICE)

    # Predict
    with torch.no_grad():
        logits = model(features_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        predictions = logits.argmax(dim=1).cpu().numpy()

    # Add predictions to dataframe
    year_df = year_df.copy()
    year_df["PRED_DEPTH"] = predictions
    year_df["PRED_LABEL"] = [ordinal_to_postseason(p) for p in predictions]
    year_df["TOURNEY_PROB"] = 1 - probs[:, 0]  # P(making tournament)

    # Sort by predicted tournament probability
    year_df = year_df.sort_values("TOURNEY_PROB", ascending=False)

    # Show predicted tournament teams
    tourney_pred = year_df[year_df["PRED_DEPTH"] > 0]
    print(f"\nPredicted Tournament Teams ({len(tourney_pred)} teams):")
    print(f"{'Team':<25} {'Predicted':>12} {'Tourney Prob':>12} {'BARTHAG':>8} {'Seed':>5}")
    print("-" * 65)

    for _, row in tourney_pred.head(68).iterrows():
        actual_ps = row.get("POSTSEASON", "")
        seed_str = f"{int(row['SEED_INT'])}" if row["SEED_INT"] > 0 else "-"
        print(
            f"  {row['TEAM']:<23} {row['PRED_LABEL']:>12} "
            f"{row['TOURNEY_PROB']:>11.1%} {row['BARTHAG']:>8.4f} {seed_str:>5}"
        )

    # Show best teams
    print(f"\nPREDICTED DEEP RUN TEAMS:")
    for depth, label in [(8, "Champions"), (7, "2ND"), (6, "F4"), (5, "E8"), (4, "S16")]:
        depth_teams = year_df[year_df["PRED_DEPTH"] >= depth]
        if len(depth_teams) > 0:
            teams_str = ", ".join(depth_teams.head(5)["TEAM"].values)
            print(f"  {label:>12}: {teams_str}")

    # Compare with actual results if available
    actual_tourney = year_df[year_df["TOURNAMENT_DEPTH"] > 0]
    if len(actual_tourney) > 0:
        correct = (year_df["PRED_DEPTH"] == year_df["TOURNAMENT_DEPTH"]).sum()
        tourney_correct = (
            (year_df["PRED_DEPTH"] > 0) & (year_df["TOURNAMENT_DEPTH"] > 0)
        ).sum()
        total_actual = (year_df["TOURNAMENT_DEPTH"] > 0).sum()
        print(f"\nActual vs Predicted:")
        print(f"  Exact match rate: {correct}/{len(year_df)} ({correct/len(year_df):.1%})")
        print(f"  Tournament teams correctly identified: {tourney_correct}/{total_actual}")

# predict march madness bracket
def predict_bracket(
    pipeline: DataPipeline,
    year: int,
    n_sims: int = 0,
    temperature: float = 1.0,
    deterministic: bool = False):
    
    print(f"\n{'='*60}")
    print(f"BRACKET SIMULATION — {year}")
    print(f"Temperature: {temperature} | Deterministic: {deterministic}")
    print(f"{'='*60}")

    model, scaler, feature_columns = load_model_b()
    df = pipeline.df_engineered

    # Get tournament teams for the year
    year_df = df[df["YEAR"] == year].copy()
    if len(year_df) == 0:
        print(f"No data found for year {year}")
        return

    # Filter to seeded teams 
    tourney_df = year_df[year_df["SEED_INT"] > 0].copy()

    if len(tourney_df) == 0:
        # If no tournament data, use Model A to predict tournament teams
        print("No tournament seeding data found. Using Model A predictions...")
        model_a, scaler_a, feature_cols_a = load_model_a()

        features = year_df[feature_cols_a].values.astype(np.float32)
        features_scaled = scaler_a.transform(features)
        features_tensor = torch.FloatTensor(features_scaled).to(DEVICE)

        with torch.no_grad():
            logits = model_a(features_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        year_df["TOURNEY_PROB"] = 1 - probs[:, 0]
        tourney_df = year_df.nlargest(64, "TOURNEY_PROB").copy()

        # Assign seeds based on ranking
        tourney_df = tourney_df.sort_values("TOURNEY_PROB", ascending=False)
        seeds = []
        for i in range(len(tourney_df)):
            seed = (i // 4) + 1
            seeds.append(min(seed, 16))
        tourney_df["SEED_INT"] = seeds

    # Create BracketTeam objects
    bracket_teams = []
    for _, row in tourney_df.iterrows():
        features = row[feature_columns].values.astype(np.float32)
        scaled_features = scaler.transform(features.reshape(1, -1)).flatten()

        team = BracketTeam(
            name=row["TEAM"],
            seed=int(row["SEED_INT"]),
            features=scaled_features,
            conference=row.get("CONF", ""),
        )
        bracket_teams.append(team)

    # Limit to 64 teams (top by seed)
    bracket_teams.sort(key=lambda t: t.seed)
    bracket_teams = bracket_teams[:64]

    # Create simulator
    simulator = BracketSimulator(
        model=model, temperature=temperature, device=DEVICE
    )

    if n_sims > 0:
        # Monte Carlo simulation
        mc_results = simulator.monte_carlo_simulation(bracket_teams, n_sims)
        print(format_monte_carlo_results(mc_results))

        # Cinderella detection
        cinderellas = simulator.identify_cinderellas(bracket_teams, n_sims=min(n_sims, 1000))
        if cinderellas:
            print("\n🌟 CINDERELLA ALERTS:")
            for c in cinderellas:
                print(
                    f"  {c['alert_level']} {c['team']} — "
                    f"S16: {c['s16_prob']:.1%}, E8: {c['e8_prob']:.1%}"
                )
    else:
        # Single bracket simulation
        results = simulator.simulate_full_bracket(
            bracket_teams, deterministic=deterministic
        )
        print(format_bracket_results(results))


# predict future performance
def predict_future(
    pipeline: DataPipeline,
    team_name: str = None,
    predict_all: bool = False):
    
    print(f"\n{'='*60}")
    print(f"FUTURE PERFORMANCE PREDICTIONS")
    print(f"{'='*60}")

    model, scaler, checkpoint = load_model_c()
    feature_columns = checkpoint["feature_columns"]
    target_names = checkpoint["target_names"]
    window_size = checkpoint["window_size"]

    df = pipeline.df_engineered
    most_recent_year = df["YEAR"].max()

    # Find teams with enough recent data
    teams_to_predict = []

    if team_name:
        teams_to_predict = [team_name]
    elif predict_all:
        # Get all teams from the most recent year
        teams_to_predict = df[df["YEAR"] == most_recent_year]["TEAM"].unique().tolist()
    else:
        print("Specify --team <name> or --all")
        return

    predictions = []

    for team in teams_to_predict:
        team_df = df[df["TEAM"] == team].sort_values("YEAR")

        if len(team_df) < window_size:
            if team_name:
                print(f"\n {team}: only {len(team_df)} seasons of data "
                      f"(need {window_size}). Skipping.")
            continue

        # Use the most recent window_size years
        recent = team_df.tail(window_size)
        recent_years = recent["YEAR"].values

        # Build input features
        window_features = []
        for _, row in recent.iterrows():
            feats = row[feature_columns].values.astype(np.float32)
            window_features.append(feats)

        input_flat = np.concatenate(window_features).reshape(1, -1)

        # Scale each window position
        n_features = len(feature_columns)
        for w in range(window_size):
            start = w * n_features
            end = (w + 1) * n_features
            input_flat[:, start:end] = scaler.transform(input_flat[:, start:end])

        # Predict
        input_tensor = torch.FloatTensor(input_flat).to(DEVICE)
        with torch.no_grad():
            pred = model(input_tensor).cpu().numpy().flatten()

        predictions.append({
            "team": team,
            "years_used": list(recent_years),
            "predictions": {name: float(val) for name, val in zip(target_names, pred)},
            "current_barthag": float(recent.iloc[-1]["BARTHAG"]),
            "current_adjoe": float(recent.iloc[-1]["ADJOE"]),
            "current_adjde": float(recent.iloc[-1]["ADJDE"]),
        })

    if not predictions:
        print("No teams with sufficient data for prediction.")
        return

    # Display results
    print(f"\nBased on {window_size}-year performance trends (most recent data):")
    print(f"Predicting metrics for the upcoming season\n")

    # Sort by predicted BARTHAG
    predictions.sort(
        key=lambda x: x["predictions"].get("BARTHAG", 0), reverse=True
    )

    print(f"{'Team':<25} {'Pred BARTHAG':>12} {'Curr BARTHAG':>12} {'Δ':>7} "
          f"{'Pred ADJOE':>10} {'Pred ADJDE':>10}")
    print("-" * 80)

    for p in predictions[:50]:
        pred = p["predictions"]
        delta = pred.get("BARTHAG", 0) - p["current_barthag"]
        trend = "up" if delta > 0.02 else "down" if delta < -0.02 else "stable"

        print(
            f"  {p['team']:<23} {pred.get('BARTHAG', 0):>11.4f} "
            f"{p['current_barthag']:>12.4f} {trend}{delta:>+5.3f} "
            f"{pred.get('ADJOE', 0):>10.1f} {pred.get('ADJDE', 0):>10.1f}"
        )

    # Show biggest risers and fallers
    if len(predictions) > 10:
        print(f"\n BIGGEST PREDICTED RISERS:")
        risers = sorted(
            predictions,
            key=lambda x: x["predictions"].get("BARTHAG", 0) - x["current_barthag"],
            reverse=True,
        )
        for p in risers[:5]:
            delta = p["predictions"]["BARTHAG"] - p["current_barthag"]
            print(f"  {p['team']:<25} Δ BARTHAG: {delta:>+.4f}")

        print(f"\n BIGGEST PREDICTED DECLINES:")
        for p in risers[-5:]:
            delta = p["predictions"]["BARTHAG"] - p["current_barthag"]
            print(f"  {p['team']:<25} Δ BARTHAG: {delta:>+.4f}")


# command system

def main():
    parser = argparse.ArgumentParser(
        description="March Madness Neural Network Predictions"
    )
    parser.add_argument(
        "--mode",
        choices=["success", "bracket", "future"],
        required=True,
        help="Prediction mode",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=2025,
        help="Year to predict for (default: 2025)",
    )
    parser.add_argument(
        "--team",
        type=str,
        default=None,
        help="Team name for future prediction",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="predict_all",
        help="Predict future rankings for all teams",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=0,
        help="Number of Monte Carlo simulations (0 = single bracket)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Upset temperature (>1 = more upsets, <1 = fewer upsets)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Always pick the favorite (no randomness)",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to downloaded dataset directory",
    )

    args = parser.parse_args()

    # Load data
    pipeline = DataPipeline(dataset_path=args.data_path)
    pipeline.load_and_prepare()

    if args.mode == "success":
        predict_success(pipeline, args.year)
    elif args.mode == "bracket":
        predict_bracket(
            pipeline,
            args.year,
            n_sims=args.sims,
            temperature=args.temperature,
            deterministic=args.deterministic,
        )
    elif args.mode == "future":
        predict_future(
            pipeline,
            team_name=args.team,
            predict_all=args.predict_all,
        )


if __name__ == "__main__":
    main()
