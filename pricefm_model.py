
# === FILE: pricefm_model.py ===
"""
Lightweight PriceFM-style model in PyTorch.
Design notes: This is a compact MLP + neighbour-aggregation block that outputs per-quantile predictions.
Inputs: last K hours per region (we train per-region models for simplicity), plus optional neighbour aggregated signal.
"""
import torch
import torch.nn as nn

class FusionBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
    def forward(self, x):
        return self.net(x)

class QuantileHead(nn.Module):
    def __init__(self, hidden_dim, n_quantiles=3):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, n_quantiles)
    def forward(self, x):
        out = self.fc(x)
        return out

class PriceFMLite(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, n_quantiles=3):
        super().__init__()
        self.fusion = FusionBlock(input_dim, hidden_dim)
        self.head = QuantileHead(hidden_dim, n_quantiles)
    def forward(self, x):
        # x: (batch, input_dim)
        h = self.fusion(x)
        q = self.head(h)
        return q
