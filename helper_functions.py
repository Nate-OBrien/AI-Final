import os
import pandas as pd
import kagglehub


LINK = "andrewsundberg/college-basketball-dataset"

# fixes different names
COLUMN_RENAME_MAP = {
    "EFGD%": "EFG_D",
    "EFG%": "EFG_O",
    "EFGD_O": "EFG_O",
    "EFGD_D": "EFG_D",
    "TOR%": "TOR",
    "TORD%": "TORD",
    "ORB%": "ORB",
    "DRB%": "DRB",
    "FTR%": "FTR",
    "FTRD%": "FTRD",
    "2P%": "2P_O",
    "2PD%": "2P_D",
    "3P%": "3P_O",
    "3PD%": "3P_D",
    "ADJ T.": "ADJ_T",
    "ADJ_T.": "ADJ_T",
    "CONF": "CONF",
    "RK": "RK",
}


# download dataset from kaggle
def download_dataset():
    path = kagglehub.dataset_download(LINK)
    print(f"Dataset downloaded to: {path}")
    return path

# loads all seasons
def load_all_seasons(dataset_path: str = None):
    if dataset_path is None:
        dataset_path = download_dataset()

    all_dfs = []

    # Try loading the combined cbb.csv first
    combined_path = os.path.join(dataset_path, "cbb.csv")
    if os.path.exists(combined_path):
        df_combined = pd.read_csv(combined_path)
        print(f"Loaded cbb.csv: {len(df_combined)} rows, years: {sorted(df_combined['YEAR'].unique()) if 'YEAR' in df_combined.columns else 'no YEAR column'}")
        df_combined = normalize_columns(df_combined)
        all_dfs.append(df_combined)
    else:
        # Fallback: load individual year files
        for year in range(2013, 2026):
            if year == 2020:
                continue  # Handle separately
            suffix = str(year)[2:]  # e.g., "13", "14", ...
            filename = f"cbb{suffix}.csv"
            filepath = os.path.join(dataset_path, filename)
            if os.path.exists(filepath):
                df = pd.read_csv(filepath)
                df["YEAR"] = year
                df = normalize_columns(df)
                all_dfs.append(df)
                print(f"Loaded {filename}: {len(df)} rows")

    # Load cbb20.csv (diff structure)
    cbb20_path = os.path.join(dataset_path, "cbb20.csv")
    if os.path.exists(cbb20_path):
        df_2020 = pd.read_csv(cbb20_path)
        df_2020["YEAR"] = 2020
        df_2020 = normalize_columns(df_2020)
        # Mark as no tournament data
        if "POSTSEASON" not in df_2020.columns:
            df_2020["POSTSEASON"] = None
        if "SEED" not in df_2020.columns:
            df_2020["SEED"] = None
        all_dfs.append(df_2020)
        print(f"Loaded cbb20.csv: {len(df_2020)} rows (COVID year, no tournament)")

    if not all_dfs:
        raise FileNotFoundError(
            f"No CSV files found in {dataset_path}. "
            "Ensure the dataset is downloaded correctly."
        )

    df_all = pd.concat(all_dfs, ignore_index=True, sort=False)

    if "YEAR" not in df_all.columns:
        raise ValueError("Combined dataframe missing YEAR column.")

    print(f"\nTotal dataset: {len(df_all)} rows across {df_all['YEAR'].nunique()} seasons")
    print(f"Years: {sorted(df_all['YEAR'].unique())}")

    return df_all

# fixes different names
def normalize_columns(df: pd.DataFrame):
    rename_dict = {}
    for old_name, new_name in COLUMN_RENAME_MAP.items():
        if old_name in df.columns and new_name not in df.columns:
            rename_dict[old_name] = new_name

    if rename_dict:
        df = df.rename(columns=rename_dict)

    df.columns = df.columns.str.strip()

    return df


# returns all features
def get_feature_columns():
    return [
        "ADJOE",   # Adjusted Offensive Efficiency
        "ADJDE",   # Adjusted Defensive Efficiency
        "BARTHAG", # Power Rating (expected win % vs avg D1 team)
        "EFG_O",   # Effective FG% (offense)
        "EFG_D",   # Effective FG% (defense)
        "TOR",     # Turnover Rate (offense)
        "TORD",    # Turnover Rate (defense, forced)
        "ORB",     # Offensive Rebound Rate
        "DRB",     # Defensive Rebound Rate
        "FTR",     # Free Throw Rate (offense)
        "FTRD",    # Free Throw Rate (defense)
        "2P_O",    # 2-Point FG% (offense)
        "2P_D",    # 2-Point FG% (defense)
        "3P_O",    # 3-Point FG% (offense)
        "3P_D",    # 3-Point FG% (defense)
        "ADJ_T",   # Adjusted Tempo
        "WAB",     # Wins Above Bubble
    ]


# gets ranking, turns to int
def postseason_to_ordinal(postseason_value):
    mapping = {
        "R68": 1,
        "R64": 2,
        "R32": 3,
        "S16": 4,
        "E8": 5,
        "F4": 6,
        "2ND": 7,
        "Champions": 8,
    }
    if pd.isna(postseason_value) or postseason_value is None:
        return 0
    return mapping.get(str(postseason_value).strip(), 0)

# gets int, turns to ranking
def ordinal_to_postseason(ordinal: int):
    mapping = {
        0: "No Tournament",
        1: "R68",
        2: "R64",
        3: "R32",
        4: "S16",
        5: "E8",
        6: "F4",
        7: "2ND",
        8: "Champions",
    }
    return mapping.get(ordinal, "Unknown")
