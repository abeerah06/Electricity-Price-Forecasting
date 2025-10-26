
# === FILE: eval.py ===
import torch
import numpy as np

def pinball_score(y_true, y_pred, q):
    # y_true, y_pred : np arrays (n_samples, horizon)
    e = y_true - y_pred
    return np.mean(np.maximum(q*e, (q-1)*e))
