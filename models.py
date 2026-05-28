import torch
import torch.nn as nn

# each of the three models

# Model A: Predicts a team's NCAA success depending on stats
class TournamentSuccessNet(nn.Module):
    def __init__(self, input_size: int = 25, num_classes: int = 9):
        super().__init__()

        self.network = nn.Sequential(
            # Layer 1
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Layer 2
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Layer 3
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Output
            nn.Linear(32, num_classes),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        return self.network(x)

    def predict_proba(self, x: torch.Tensor):
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)


# Predicts a matchup outcome for 2 teams
class MatchupNet(nn.Module):
    def __init__(self, input_size: int = 51):
        super().__init__()

        self.network = nn.Sequential(
            # Layer 1
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Layer 2
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Layer 3
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Output
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        return self.network(x)

    def predict_matchup(
        self,
        team_a_features: torch.Tensor,
        team_b_features: torch.Tensor,
        seed_diff: float):
        
        self.eval()
        with torch.no_grad():
            seed_tensor = torch.FloatTensor([[seed_diff]])
            x = torch.cat([team_a_features, team_b_features, seed_tensor], dim=1)
            return self.forward(x).item()

# predicts how a team will perform in the future
class RankingPredictorNet(nn.Module):
    def __init__(self, input_size: int = 75, output_size: int = 4):
        super().__init__()

        self.network = nn.Sequential(
            # Layer 1
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Layer 2
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Layer 3
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            # Output (no activation — regression)
            nn.Linear(32, output_size),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        return self.network(x)

    def predict(self, x: torch.Tensor):
        self.eval()
        with torch.no_grad():
            return self.forward(x)
