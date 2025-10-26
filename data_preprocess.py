import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


DATA_CSV = os.path.join('Data','EU_Spatiotemporal_Energy_Data.csv')


def load_raw(path=DATA_CSV):
    df = pd.read_csv(path, parse_dates=['CET'])
    df = df.rename(columns={'CET': 'timestamp'})

    return df


def basic_preprocess(df):
    # Identify time column
    ts_col = 'timestamp'

    # Select all columns that are day-ahead prices
    price_cols = [c for c in df.columns if c.endswith('-DA_price')]

    # Melt from wide to long format
    long_df = df.melt(id_vars=[ts_col], value_vars=price_cols,
                      var_name='region', value_name='price')

    # Clean up region names (e.g., "AT-DA_price" → "AT")
    long_df['region'] = long_df['region'].str.replace('-DA_price', '', regex=False)

    # Drop rows with missing prices (if any)
    long_df = long_df.dropna(subset=['price']).reset_index(drop=True)

    return long_df



def add_calendar_features(df):
    # df: DataFrame with DatetimeIndex
    X = pd.DataFrame(index=df.index)
    X['hour'] = X.index.hour
    X['dow'] = X.index.weekday
    X['month'] = X.index.month
    # cyclical encoding for hour
    X['hour_sin'] = np.sin(2*np.pi*X['hour']/24)
    X['hour_cos'] = np.cos(2*np.pi*X['hour']/24)
    return X


def train_val_test_split(df, val_days=14, test_days=14):
    # Ensure timestamp is datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

    # Sort and set timestamp as index (so .index works correctly)
    df = df.sort_values('timestamp').set_index('timestamp')

    # Find last timestamp
    last = df.index.max()

    # Define split points
    test_start = last - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)

    # Slice by time
    train = df[df.index < val_start]
    val = df[(df.index >= val_start) & (df.index < test_start)]
    test = df[df.index >= test_start]

    return train, val, test



if __name__ == '__main__':
    df = load_raw()
    wide = basic_preprocess(df)
    train, val, test = train_val_test_split(wide)
    print('shapes', wide.shape, train.shape, val.shape, test.shape)