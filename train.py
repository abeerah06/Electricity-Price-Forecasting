import os
import torch
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import numpy as np
import pandas as pd
from tqdm import tqdm
from utils import set_seed, quantile_loss

class RegionDataset(Dataset):
    def __init__(self, series, input_len=24, horizon=24, region=None):
        self.series = series
        self.input_len = input_len
        self.horizon = horizon
        self.region = region
        self.col = region

        # --- Fix: enforce numeric only ---
        self.values = pd.to_numeric(series[self.col], errors='coerce').fillna(0).values.astype(np.float32)

    def __len__(self):
        return max(0, len(self.values) - self.input_len - self.horizon + 1)

    def __getitem__(self, idx):
        s = self.values[idx: idx + self.input_len]
        t = self.values[idx + self.input_len: idx + self.input_len + self.horizon]
        return torch.FloatTensor(s), torch.FloatTensor(t)


def train_loop(model, dataloader, optimizer, quantiles, device):
    model.train()
    total = 0.0
    for x, y in tqdm(dataloader):
        x = x.to(device)
        y = y.to(device)
        inp = x.view(x.size(0), -1)
        preds = model(inp)
        preds = preds.unsqueeze(1).repeat(1, y.size(1), 1)
        loss = quantile_loss(preds, y, quantiles.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(dataloader.dataset)
