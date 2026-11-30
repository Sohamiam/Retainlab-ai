"""Three-branch fusion network: account attributes, activity series, behaviour totals."""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn


class FusionNet(nn.Module):
    def __init__(self, n_static: int, n_behaviour: int, n_channels: int):
        super().__init__()
        self.static = nn.Sequential(nn.Linear(n_static, 32), nn.ReLU(), nn.Dropout(0.3))
        self.series = nn.Sequential(
            nn.Conv1d(n_channels, 8, kernel_size=7, padding=3), nn.ReLU(),
            nn.AvgPool1d(7), nn.Flatten(), nn.Linear(8 * (90 // 7), 16), nn.ReLU(),
        )
        self.behaviour = nn.Sequential(nn.Linear(n_behaviour, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, static, series, behaviour):
        joined = torch.cat([self.static(static), self.series(series), self.behaviour(behaviour)], dim=1)
        return self.head(joined).squeeze(1)


def predict(model: FusionNet, inputs) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(*inputs)).numpy()


def train_fusion(train, y_train, val, y_val, seed: int, epochs: int = 60, patience: int = 8) -> FusionNet:
    """Early stopping on validation PR-AUC. The test split is never seen here."""
    torch.manual_seed(seed)
    model = FusionNet(train[0].shape[1], train[2].shape[1], train[1].shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    target = torch.tensor(y_train, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, waited = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(target), generator=generator).split(128):
            optimiser.zero_grad()
            loss_fn(model(*(x[batch] for x in train)), target[batch]).backward()
            optimiser.step()
        score = average_precision_score(y_val, predict(model, val))
        if score > best:
            best, best_state, waited = score, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model
