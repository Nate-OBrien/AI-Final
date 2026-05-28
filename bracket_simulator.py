import numpy as np
import torch
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from models import MatchupNet
from helper_functions import ordinal_to_postseason

REGION_MATCHUPS_R64 = [
    (1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)
]
REGION_NAMES = ["East", "West", "South", "Midwest"]

# class for a team in the bracket
class BracketTeam:
    def __init__(
        self,
        name: str,
        seed: int,
        features: np.ndarray,
        region: str = "",
        conference: str = "",
    ):
        self.name = name
        self.seed = seed
        self.features = features
        self.region = region
        self.conference = conference

    def __repr__(self):
        return f"({self.seed}) {self.name}"

# class for bracket
class BracketSimulator:
    def __init__(self, model: MatchupNet, temperature: float = 1.0, device: torch.device = None):
        self.model = model
        self.model.eval()
        self.temperature = temperature
        self.device = device or torch.device("cpu")

    def predict_matchup(self, team_a: BracketTeam, team_b: BracketTeam):
        with torch.no_grad():
            features_a = torch.FloatTensor(team_a.features).unsqueeze(0).to(self.device)
            features_b = torch.FloatTensor(team_b.features).unsqueeze(0).to(self.device)
            seed_diff = torch.FloatTensor([[team_a.seed - team_b.seed]]).to(self.device)

            x = torch.cat([features_a, features_b, seed_diff], dim=1)
            prob = self.model(x).item()

        # Apply temperature scaling
        if self.temperature != 1.0:
            # Convert probability to logit, scale, convert back
            eps = 1e-7
            prob = np.clip(prob, eps, 1 - eps)
            logit = np.log(prob / (1 - prob))
            logit /= self.temperature
            prob = 1.0 / (1.0 + np.exp(-logit))

        return prob

    def simulate_game(self, team_a: BracketTeam, team_b: BracketTeam, deterministic: bool = False):
        prob_a_wins = self.predict_matchup(team_a, team_b)

        if deterministic:
            winner = team_a if prob_a_wins >= 0.5 else team_b
        else:
            winner = team_a if np.random.random() < prob_a_wins else team_b

        win_prob = prob_a_wins if winner == team_a else (1 - prob_a_wins)
        return winner, win_prob

    def build_bracket(self, teams: List[BracketTeam]):
        regions = defaultdict(list)

        # Check if teams have region assignments
        has_regions = any(t.region for t in teams)

        if has_regions:
            for team in teams:
                if team.region:
                    regions[team.region].append(team)
                # Handle First Four teams (R68) — they'll be added to regions later
        else:
            # Auto-assign regions: distribute seeds evenly
            # Sort by seed, then distribute round-robin to 4 regions
            sorted_teams = sorted(teams, key=lambda t: (t.seed, t.name))

            # Group by seed
            seed_groups = defaultdict(list)
            for team in sorted_teams:
                seed_groups[team.seed].append(team)

            for seed in range(1, 17):
                seed_team_list = seed_groups.get(seed, [])
                for i, team in enumerate(seed_team_list[:4]):
                    region_name = REGION_NAMES[i % 4]
                    team.region = region_name
                    regions[region_name].append(team)

        # Sort each region by seed
        for region in regions:
            regions[region].sort(key=lambda t: t.seed)

        return dict(regions)

    def simulate_region(self, teams: List[BracketTeam], deterministic: bool = False):
        games = []

        # Index teams by seed for easy matchup lookup
        seed_map = {}
        for team in teams:
            seed_map[team.seed] = team

        # Round of 64 (8 games)
        r64_winners = []
        for seed_a, seed_b in REGION_MATCHUPS_R64:
            if seed_a in seed_map and seed_b in seed_map:
                team_a = seed_map[seed_a]
                team_b = seed_map[seed_b]
                winner, prob = self.simulate_game(team_a, team_b, deterministic)
                loser = team_b if winner == team_a else team_a
                is_upset = winner.seed > loser.seed
                games.append({
                    "round": "R64",
                    "team_a": str(team_a),
                    "team_b": str(team_b),
                    "winner": str(winner),
                    "win_prob": prob,
                    "upset": is_upset,
                })
                r64_winners.append(winner)

        # Round of 32 (4 games) — adjacent R64 winners play
        r32_winners = []
        for i in range(0, len(r64_winners), 2):
            if i + 1 < len(r64_winners):
                team_a = r64_winners[i]
                team_b = r64_winners[i + 1]
                winner, prob = self.simulate_game(team_a, team_b, deterministic)
                loser = team_b if winner == team_a else team_a
                is_upset = winner.seed > loser.seed
                games.append({
                    "round": "R32",
                    "team_a": str(team_a),
                    "team_b": str(team_b),
                    "winner": str(winner),
                    "win_prob": prob,
                    "upset": is_upset,
                })
                r32_winners.append(winner)

        # Sweet 16 (2 games)
        s16_winners = []
        for i in range(0, len(r32_winners), 2):
            if i + 1 < len(r32_winners):
                team_a = r32_winners[i]
                team_b = r32_winners[i + 1]
                winner, prob = self.simulate_game(team_a, team_b, deterministic)
                loser = team_b if winner == team_a else team_a
                is_upset = winner.seed > loser.seed
                games.append({
                    "round": "S16",
                    "team_a": str(team_a),
                    "team_b": str(team_b),
                    "winner": str(winner),
                    "win_prob": prob,
                    "upset": is_upset,
                })
                s16_winners.append(winner)

        # Elite 8 (1 game)
        if len(s16_winners) >= 2:
            team_a = s16_winners[0]
            team_b = s16_winners[1]
            winner, prob = self.simulate_game(team_a, team_b, deterministic)
            loser = team_b if winner == team_a else team_a
            is_upset = winner.seed > loser.seed
            games.append({
                "round": "E8",
                "team_a": str(team_a),
                "team_b": str(team_b),
                "winner": str(winner),
                "win_prob": prob,
                "upset": is_upset,
            })
            region_champion = winner
        else:
            region_champion = s16_winners[0] if s16_winners else r32_winners[0]

        return region_champion, games

    # simulates full bracket
    def simulate_full_bracket(self, teams: List[BracketTeam], deterministic: bool = False):
        # Build bracket regions
        regions = self.build_bracket(teams)
        all_games = []
        region_champions = {}

        # Simulate each region
        for region_name in REGION_NAMES:
            if region_name not in regions:
                continue
            region_teams = regions[region_name]
            if len(region_teams) < 2:
                continue

            champion, games = self.simulate_region(
                region_teams, deterministic=deterministic
            )
            region_champions[region_name] = champion
            for g in games:
                g["region"] = region_name
            all_games.extend(games)

        # Final Four
        f4_teams = list(region_champions.values())
        f4_winners = []

        if len(f4_teams) >= 2:
            # Semifinal 1: East vs West (or first two)
            team_a, team_b = f4_teams[0], f4_teams[1]
            winner, prob = self.simulate_game(team_a, team_b, deterministic)
            loser = team_b if winner == team_a else team_a
            all_games.append({
                "round": "F4",
                "region": "Final Four",
                "team_a": str(team_a),
                "team_b": str(team_b),
                "winner": str(winner),
                "win_prob": prob,
                "upset": winner.seed > loser.seed,
            })
            f4_winners.append(winner)

        if len(f4_teams) >= 4:
            # Semifinal 2: South vs Midwest (or last two)
            team_a, team_b = f4_teams[2], f4_teams[3]
            winner, prob = self.simulate_game(team_a, team_b, deterministic)
            loser = team_b if winner == team_a else team_a
            all_games.append({
                "round": "F4",
                "region": "Final Four",
                "team_a": str(team_a),
                "team_b": str(team_b),
                "winner": str(winner),
                "win_prob": prob,
                "upset": winner.seed > loser.seed,
            })
            f4_winners.append(winner)

        # Championship
        champion = None
        if len(f4_winners) >= 2:
            team_a, team_b = f4_winners[0], f4_winners[1]
            winner, prob = self.simulate_game(team_a, team_b, deterministic)
            loser = team_b if winner == team_a else team_a
            all_games.append({
                "round": "Championship",
                "region": "Championship",
                "team_a": str(team_a),
                "team_b": str(team_b),
                "winner": str(winner),
                "win_prob": prob,
                "upset": winner.seed > loser.seed,
            })
            champion = winner
        elif f4_winners:
            champion = f4_winners[0]

        # Count upsets
        upsets = [g for g in all_games if g.get("upset", False)]

        return {
            "champion": str(champion) if champion else "Unknown",
            "champion_seed": champion.seed if champion else 0,
            "region_champions": {
                r: str(t) for r, t in region_champions.items()
            },
            "all_games": all_games,
            "total_games": len(all_games),
            "total_upsets": len(upsets),
            "upsets": upsets,
        }

    # runs multiple times to get probabilities
    def monte_carlo_simulation(self, teams: List[BracketTeam], n_simulations: int = 10000):
        print(f"\nRunning {n_simulations} bracket simulations...")

        # Track how far each team advances
        round_counts = defaultdict(lambda: defaultdict(int))
        champion_counts = defaultdict(int)

        round_names = ["R64", "R32", "S16", "E8", "F4", "Championship", "Champion"]

        for sim in range(n_simulations):
            if (sim + 1) % (n_simulations // 10) == 0:
                print(f"  Simulation {sim + 1}/{n_simulations}")

            result = self.simulate_full_bracket(teams, deterministic=False)

            # Count champion
            champion_counts[result["champion"]] += 1

            # Count round appearances
            for game in result["all_games"]:
                winner = game["winner"]
                round_name = game["round"]
                round_counts[winner][round_name] += 1

            # Champion also gets credit for all prior rounds
            if result["champion"]:
                round_counts[result["champion"]]["Champion"] += 1

        # Convert to probabilities
        team_probs = {}
        for team in teams:
            team_str = str(team)
            probs = {}
            for round_name in round_names:
                probs[round_name] = round_counts[team_str].get(round_name, 0) / n_simulations
            probs["Championship"] = champion_counts.get(team_str, 0) / n_simulations
            team_probs[team_str] = probs

        # Sort by championship probability
        sorted_teams = sorted(
            team_probs.items(),
            key=lambda x: x[1].get("Championship", 0),
            reverse=True,
        )

        return {
            "team_probabilities": dict(sorted_teams),
            "n_simulations": n_simulations,
            "top_championship_contenders": [
                {"team": t, "prob": p["Championship"]}
                for t, p in sorted_teams[:10]
            ],
        }

    #get cinderella teams
    def identify_cinderellas(self, teams: List[BracketTeam], n_sims: int = 1000):
        mc_results = self.monte_carlo_simulation(teams, n_simulations=n_sims)
        cinderellas = []

        for team in teams:
            if team.seed >= 10:
                team_str = str(team)
                probs = mc_results["team_probabilities"].get(team_str, {})
                s16_prob = probs.get("S16", 0)
                e8_prob = probs.get("E8", 0)

                # A typical 10+ seed makes the S16 maybe 5-8% of the time
                if s16_prob > 0.08 or e8_prob > 0.03:
                    cinderellas.append({
                        "team": team_str,
                        "seed": team.seed,
                        "s16_prob": s16_prob,
                        "e8_prob": e8_prob,
                        "championship_prob": probs.get("Championship", 0),
                        "alert_level": " HIGH" if s16_prob > 0.15 else "⚡ MEDIUM",
                    })

        cinderellas.sort(key=lambda x: x["s16_prob"], reverse=True)
        return cinderellas


def format_bracket_results(results: dict):
    lines = []
    lines.append("=" * 70)
    lines.append(" MARCH MADNESS BRACKET SIMULATION")
    lines.append("=" * 70)

    # Region champions
    lines.append("\n REGION CHAMPIONS:")
    for region, champ in results["region_champions"].items():
        lines.append(f"  {region}: {champ}")

    # Final Four + Championship
    lines.append("\n FINAL FOUR & CHAMPIONSHIP:")
    f4_games = [g for g in results["all_games"] if g["round"] in ("F4", "Championship")]
    for game in f4_games:
        lines.append(
            f"  [{game['round']}] {game['team_a']} vs {game['team_b']} "
            f"→ {game['winner']} ({game['win_prob']:.1%})"
        )

    lines.append(f"\n CHAMPION: {results['champion']}")
    lines.append(f" Total games: {results['total_games']}")
    lines.append(f" Upsets: {results['total_upsets']}")

    # Notable upsets
    if results["upsets"]:
        lines.append("\n UPSETS:")
        for upset in results["upsets"][:10]:
            lines.append(
                f"  [{upset['round']}] {upset['winner']} over "
                f"{upset['team_a'] if upset['winner'] != upset['team_a'] else upset['team_b']}"
            )

    lines.append("=" * 70)
    return "\n".join(lines)

# format simulations
def format_monte_carlo_results(mc_results: dict):
    lines = []
    lines.append("=" * 70)
    lines.append(f" MONTE CARLO BRACKET SIMULATION ({mc_results['n_simulations']:,} runs)")
    lines.append("=" * 70)

    lines.append("\n TOP CHAMPIONSHIP CONTENDERS:")
    lines.append(f"{'Team':<30} {'Championship':>13} {'Final Four':>11} {'Elite 8':>9}")
    lines.append("-" * 65)

    for entry in mc_results["top_championship_contenders"]:
        team = entry["team"]
        probs = mc_results["team_probabilities"][team]
        lines.append(
            f"  {team:<28} {probs.get('Championship', 0):>11.1%} "
            f"{probs.get('F4', 0):>11.1%} {probs.get('E8', 0):>9.1%}"
        )

    lines.append("=" * 70)
    return "\n".join(lines)
