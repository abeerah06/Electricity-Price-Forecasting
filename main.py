
# === FILE: Main.py ===
"""
Main script to run preprocess -> baseline -> train -> evaluate
Usage examples:
  python Main.py --mode all
  python Main.py --mode preprocess
"""
import argparse
import os
from data_preprocess import load_raw, basic_preprocess, train_val_test_split, add_calendar_features
from train import RegionDataset, train_loop
from pricefm_model import PriceFMLite
from utils import set_seed
import torch
import numpy as np
import joblib

RESULT_DIR = 'Result'
MODEL_DIR = 'Model'
FIG_DIR = 'Figure'
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def run_preprocess():
    df = load_raw()
    wide = basic_preprocess(df)
    train, val, test = train_val_test_split(wide)
    joblib.dump({'train':train, 'val':val, 'test':test}, os.path.join(RESULT_DIR,'splits.pkl'))
    print('Saved splits to', RESULT_DIR)


def run_baseline(region, n_train=1000):
    data = joblib.load(os.path.join(RESULT_DIR,'splits.pkl'))
    train = data['train']
    val = data['val']
    # simple persistence baseline
    val_series = val[region]
    # compare persistence y_t -> y_{t+1}
    preds = val_series.shift(1).fillna(method='bfill')
    from eval import pinball_score
    # median pinball approx
    y_true = val_series.values
    y_pred = preds.values
    np.save(os.path.join(RESULT_DIR, f'persistence_{region}.npy'), y_pred)
    print('Persistence saved')


def run_train(region, epochs=5, lr=1e-3):
    set_seed(42)
    data = joblib.load(os.path.join(RESULT_DIR,'splits.pkl'))
    train = data['train']
    val = data['val']
    ds = RegionDataset(train, input_len=24, horizon=24, region=region)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = PriceFMLite(input_dim=24, hidden_dim=128, n_quantiles=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    quantiles = torch.tensor([0.1, 0.5, 0.9])
    for ep in range(epochs):
        loss = train_loop(model, dl, optimizer, quantiles, device)
        print(f'epoch {ep} loss {loss:.6f}')
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, f'pricefm_{region}.pt'))
    print('Saved model')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['preprocess','baseline','train','all'], default='all')
    parser.add_argument('--region', default=None)
    args = parser.parse_args()
    if args.mode in ('preprocess','all'):
        run_preprocess()
    if args.mode in ('baseline','all'):
        if args.region is None:
            # pick the first region column
            splits = joblib.load(os.path.join(RESULT_DIR,'splits.pkl'))
            region = splits['train'].columns[0]
        else:
            region = args.region
        run_baseline(region)
    if args.mode in ('train','all'):
        if args.region is None:
            splits = joblib.load(os.path.join(RESULT_DIR,'splits.pkl'))
            region = splits['train'].columns[0]
        else:
            region = args.region
        run_train(region)

# === END OF FILE ===
