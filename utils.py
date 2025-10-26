import torch
import random
import numpy as np


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# quantile (pinball) loss
import torch.nn.functional as F


def quantile_loss(preds, target, quantiles):
    # preds: (batch, horizon, nq)
    # target: (batch, horizon)
    errors = target.unsqueeze(-1) - preds
    loss = torch.max((quantiles - 1) * errors, quantiles * errors)
    return loss.mean()