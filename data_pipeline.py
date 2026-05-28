import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from itertools import combinations

from helper_functions import (
    load_all_seasons,
    download_dataset,
    get_feature_columns,
    postseason_to_ordinal,
)

RAW_FEATURES = get_feature_columns()
POSTSEASON_CLASSES = [
    "No Tournament", "R68", "R64", "R32", "S16", "E8", "F4", "2ND", "Champions"
]

# NCAA bracket first-round seed matchups (1v16, 2v15, ... 8v9)
FIRST_ROUND_MATCHUPS = [(1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)]

# gets added detail on team performance
def engineer_features(df: pd.DataFrame):
    df = df.copy()

    # Win percentage
    if "W" in df.columns and "G" in df.columns:
        df["WIN_PCT"] = df["W"] / df["G"].replace(0, 1)
    elif "W" in df.columns:
        # Estimate games played if G is missing
        df["WIN_PCT"] = df["W"] / 30.0  # Approximate
    else:
        df["WIN_PCT"] = 0.5

    # Net efficiency (offense - defense, higher is better)
    df["NET_EFF"] = df["ADJOE"] - df["ADJDE"]

    # Offensive/Defensive efficiency ratio
    df["EFF_RATIO"] = df["ADJOE"] / df["ADJDE"].replace(0, 1)

    # WAB per game (if games column available)
    if "G" in df.columns:
        df["WAB_PG"] = df["WAB"] / df["G"].replace(0, 1)
    else:
        df["WAB_PG"] = df["WAB"] / 30.0

    # Conference strength: average BARTHAG of all teams in the same conference & year
    if "CONF" in df.columns and "YEAR" in df.columns:
        conf_strength = df.groupby(["YEAR", "CONF"])["BARTHAG"].transform("mean")
        df["CONF_STRENGTH"] = conf_strength
    else:
        df["CONF_STRENGTH"] = df["BARTHAG"]

    # Turnover margin (forced turnovers - own turnovers)
    df["TO_MARGIN"] = df["TORD"] - df["TOR"]

    # Shooting efficiency composite (2P and 3P weighted)
    df["SHOOT_EFF"] = 0.6 * df["2P_O"] + 0.4 * df["3P_O"]

    # Defensive shooting efficiency (lower is better for defense)
    df["DEF_SHOOT_EFF"] = 0.6 * df["2P_D"] + 0.4 * df["3P_D"]

    return df

# return new data
def get_engineered_feature_columns():
    return RAW_FEATURES + [
        "WIN_PCT",
        "NET_EFF",
        "EFF_RATIO",
        "WAB_PG",
        "CONF_STRENGTH",
        "TO_MARGIN",
        "SHOOT_EFF",
        "DEF_SHOOT_EFF",
    ]


# creates the dataset
class DataPipeline:
    def __init__(self, dataset_path: str = None):
        self.dataset_path = dataset_path
        self.df_raw = None
        self.df_engineered = None
        self.feature_columns = get_engineered_feature_columns()
        self.scaler = StandardScaler()
        self._fitted = False

    def load_and_prepare(self):
        # Load raw data
        self.df_raw = load_all_seasons(self.dataset_path)

        # Engineer features
        print("\nEngineering features...")
        self.df_engineered = engineer_features(self.df_raw)

        # Encode tournament depth
        self.df_engineered["TOURNAMENT_DEPTH"] = self.df_engineered["POSTSEASON"].apply(
            postseason_to_ordinal
        )

        # Encode seed (NaN → 0 for non-tournament teams)
        self.df_engineered["SEED_INT"] = (
            self.df_engineered["SEED"].fillna(0).astype(int)
        )

        # Handle missing feature values
        for col in self.feature_columns:
            if col in self.df_engineered.columns:
                self.df_engineered[col] = self.df_engineered[col].fillna(
                    self.df_engineered[col].median()
                )

        # Verify all feature columns exist
        missing_cols = [
            c for c in self.feature_columns if c not in self.df_engineered.columns
        ]
        if missing_cols:
            print(f"WARNING: Missing feature columns: {missing_cols}")
            # Remove missing columns from feature list
            self.feature_columns = [
                c for c in self.feature_columns if c in self.df_engineered.columns
            ]

        print(f"\nPrepared {len(self.df_engineered)} team-seasons")
        print(f"Features: {len(self.feature_columns)} columns")
        print(f"Tournament teams: {(self.df_engineered['TOURNAMENT_DEPTH'] > 0).sum()}")
        print(f"Years: {sorted(self.df_engineered['YEAR'].unique())}")

        return self.df_engineered

    def fit_scaler(self, df: pd.DataFrame):
        features = df[self.feature_columns].values.astype(np.float32)
        self.scaler.fit(features)
        self._fitted = True

    def transform_features(self, df: pd.DataFrame):
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit_scaler() first.")
        features = df[self.feature_columns].values.astype(np.float32)
        return self.scaler.transform(features).astype(np.float32)

    def get_tournament_years(self):
        df = self.df_engineered
        tourney_years = sorted(
            df[df["TOURNAMENT_DEPTH"] > 0]["YEAR"].unique()
        )
        return tourney_years

    def leave_one_year_out_splits(self, years: list = None):
        if years is None:
            years = self.get_tournament_years()

        for val_year in years:
            train_df = self.df_engineered[
                (self.df_engineered["YEAR"] != val_year)
                & (self.df_engineered["YEAR"] != 2020)  # Exclude COVID year from training
            ].copy()
            val_df = self.df_engineered[
                self.df_engineered["YEAR"] == val_year
            ].copy()
            yield train_df, val_df, val_year

    # actually creates datasets
    def create_team_season_dataset(self, df: pd.DataFrame, fit_scaler: bool = False):
        if fit_scaler:
            self.fit_scaler(df)

        features = self.transform_features(df)
        labels = df["TOURNAMENT_DEPTH"].values.astype(np.int64)

        return TeamSeasonDataset(features, labels)

    def create_matchup_dataset(self, df: pd.DataFrame, fit_scaler: bool = False, augment: bool = True):
        if fit_scaler:
            self.fit_scaler(df)

        # Filter to tournament teams only
        tourney_df = df[df["TOURNAMENT_DEPTH"] > 0].copy()

        matchups = []
        years = tourney_df["YEAR"].unique()

        for year in years:
            year_df = tourney_df[tourney_df["YEAR"] == year]
            year_matchups = self._generate_bracket_matchups(year_df)
            matchups.extend(year_matchups)

        if not matchups:
            raise ValueError("No matchups generated. Check tournament data.")

        # Build feature arrays
        team_a_features = []
        team_b_features = []
        seed_diffs = []
        labels = []

        for m in matchups:
            team_a_features.append(m["team_a_features"])
            team_b_features.append(m["team_b_features"])
            seed_diffs.append(m["seed_diff"])
            labels.append(m["team_a_wins"])

        team_a_features = np.array(team_a_features, dtype=np.float32)
        team_b_features = np.array(team_b_features, dtype=np.float32)
        seed_diffs = np.array(seed_diffs, dtype=np.float32).reshape(-1, 1)
        labels = np.array(labels, dtype=np.float32)

        # Scale features
        team_a_scaled = self.scaler.transform(team_a_features)
        team_b_scaled = self.scaler.transform(team_b_features)

        if augment:
            # Add reversed matchups (swap A and B, flip label)
            team_a_aug = np.vstack([team_a_scaled, team_b_scaled])
            team_b_aug = np.vstack([team_b_scaled, team_a_scaled])
            seed_diffs_aug = np.vstack([seed_diffs, -seed_diffs])
            labels_aug = np.concatenate([labels, 1.0 - labels])

            team_a_scaled = team_a_aug.astype(np.float32)
            team_b_scaled = team_b_aug.astype(np.float32)
            seed_diffs = seed_diffs_aug.astype(np.float32)
            labels = labels_aug.astype(np.float32)

        return MatchupDataset(team_a_scaled, team_b_scaled, seed_diffs, labels)

    # makes matchups
    def _generate_bracket_matchups(self, year_df: pd.DataFrame):
        matchups = []
        feature_cols = self.feature_columns

        # Index teams by seed
        seed_teams = {}
        for _, row in year_df.iterrows():
            seed = int(row["SEED_INT"])
            if seed > 0:
                depth = int(row["TOURNAMENT_DEPTH"])
                features = row[feature_cols].values.astype(np.float32)
                team_info = {
                    "team": row.get("TEAM", "Unknown"),
                    "seed": seed,
                    "depth": depth,
                    "features": features,
                }
                if seed not in seed_teams:
                    seed_teams[seed] = []
                seed_teams[seed].append(team_info)

        # Generate first-round matchups by seed pairing
        for seed_a, seed_b in FIRST_ROUND_MATCHUPS:
            teams_a = seed_teams.get(seed_a, [])
            teams_b = seed_teams.get(seed_b, [])

            # Match teams from the same bracket region
            for i in range(min(len(teams_a), len(teams_b))):
                ta = teams_a[i]
                tb = teams_b[i]
                winner = 1.0 if ta["depth"] > tb["depth"] else 0.0
                # If same depth, higher seed (lower number) assumed to win
                if ta["depth"] == tb["depth"]:
                    winner = 1.0 if ta["seed"] < tb["seed"] else 0.0

                matchups.append({
                    "team_a_features": ta["features"],
                    "team_b_features": tb["features"],
                    "seed_diff": float(ta["seed"] - tb["seed"]),
                    "team_a_wins": winner,
                })

        # Also generate cross-seed matchups from teams that met in later rounds
        # Group by depth and create matchups between teams eliminated at adjacent rounds
        depth_teams = {}
        for seed, teams in seed_teams.items():
            for t in teams:
                d = t["depth"]
                if d not in depth_teams:
                    depth_teams[d] = []
                depth_teams[d].append(t)

        # Teams that went further beat teams that didn't
        depths = sorted(depth_teams.keys())
        for i in range(len(depths)):
            for j in range(i + 1, len(depths)):
                winners = depth_teams[depths[j]]
                losers = depth_teams[depths[i]]
                # Sample some matchups (not all combinations — too many)
                for w in winners[:4]:
                    for l in losers[:2]:
                        matchups.append({
                            "team_a_features": w["features"],
                            "team_b_features": l["features"],
                            "seed_diff": float(w["seed"] - l["seed"]),
                            "team_a_wins": 1.0,
                        })

        return matchups

    # ranks teams
    def create_ranking_dataset(self, df: pd.DataFrame, window_size: int = 3, fit_scaler: bool = False):
        if fit_scaler:
            self.fit_scaler(df)

        feature_cols = self.feature_columns
        target_cols = ["BARTHAG", "ADJOE", "ADJDE"]

        # Add WIN_PCT to targets if available
        if "WIN_PCT" in df.columns:
            target_cols.append("WIN_PCT")

        # Find teams with enough consecutive years
        inputs = []
        targets = []

        teams = df["TEAM"].unique()

        for team in teams:
            team_df = df[df["TEAM"] == team].sort_values("YEAR")
            years = team_df["YEAR"].values

            for i in range(len(years) - window_size):
                window_years = years[i: i + window_size]
                target_year = years[i + window_size]

                # Check for consecutive (or near-consecutive, allowing gap for 2020)
                year_diffs = np.diff(window_years)
                # Allow gaps of 1 or 2 (to handle 2020 skip)
                if np.all(year_diffs <= 2):
                    window_data = team_df[
                        team_df["YEAR"].isin(window_years)
                    ]
                    target_data = team_df[team_df["YEAR"] == target_year]

                    if len(window_data) == window_size and len(target_data) == 1:
                        # Flatten window features
                        window_features = []
                        for _, row in window_data.iterrows():
                            feats = row[feature_cols].values.astype(np.float32)
                            window_features.append(feats)

                        input_flat = np.concatenate(window_features)

                        # Target: key metrics for next year
                        target_row = target_data.iloc[0]
                        target_values = target_row[target_cols].values.astype(np.float32)

                        inputs.append(input_flat)
                        targets.append(target_values)

        if not inputs:
            raise ValueError("No valid multi-year windows found for ranking prediction.")

        inputs = np.array(inputs, dtype=np.float32)
        targets = np.array(targets, dtype=np.float32)

        # Scale inputs (each window position independently via full scaler)
        n_features = len(feature_cols)
        for w in range(window_size):
            start_col = w * n_features
            end_col = (w + 1) * n_features
            inputs[:, start_col:end_col] = self.scaler.transform(
                inputs[:, start_col:end_col]
            )

        print(f"Ranking dataset: {len(inputs)} samples from {len(set(teams))} teams")

        return RankingDataset(inputs, targets, target_cols)

    def get_class_weights(self, df: pd.DataFrame):
        labels = df["TOURNAMENT_DEPTH"].values
        n_classes = 9
        counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
        # Avoid division by zero
        counts = np.maximum(counts, 1.0)
        weights = 1.0 / counts
        weights = weights / weights.sum() * n_classes  # Normalize
        return torch.FloatTensor(weights)

# classes for datasets
class TeamSeasonDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class MatchupDataset(Dataset):
    def __init__(
        self,
        team_a_features: np.ndarray,
        team_b_features: np.ndarray,
        seed_diffs: np.ndarray,
        labels: np.ndarray,
    ):
        self.team_a = torch.FloatTensor(team_a_features)
        self.team_b = torch.FloatTensor(team_b_features)
        self.seed_diffs = torch.FloatTensor(seed_diffs)
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Concatenate: [team_a_features, team_b_features, seed_diff]
        combined = torch.cat([
            self.team_a[idx],
            self.team_b[idx],
            self.seed_diffs[idx],
        ])
        return combined, self.labels[idx]

class RankingDataset(Dataset):
    def __init__(
        self, inputs: np.ndarray, targets: np.ndarray, target_names: list
    ):
        self.inputs = torch.FloatTensor(inputs)
        self.targets = torch.FloatTensor(targets)
        self.target_names = target_names

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]
