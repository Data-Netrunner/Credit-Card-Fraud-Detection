"""
Chronological train / validation / test split.

A random split lets the model learn from transactions that happened *after*
the ones it's tested on. A fraud model in production never gets that
advantage, so the honest test is: train on the past, score the future.

- train:      fit the models
- validation: choose the alert threshold (never used for fitting)
- test:       touched once, for the final reported numbers
"""

import pandas as pd

from fraud import config


def time_split(df: pd.DataFrame, train_frac=config.TRAIN_FRAC, valid_frac=config.VALID_FRAC):
    if not 0 < train_frac < 1 or not 0 < valid_frac < 1 or train_frac + valid_frac >= 1:
        raise ValueError("train_frac and valid_frac must be in (0, 1) and sum to less than 1")

    df = df.sort_values(config.TIME_COL, kind="stable").reset_index(drop=True)
    n = len(df)
    i_train = int(n * train_frac)
    i_valid = int(n * (train_frac + valid_frac))
    return df.iloc[:i_train], df.iloc[i_train:i_valid], df.iloc[i_valid:]


def xy(df: pd.DataFrame):
    """Split a frame into features and label."""
    return df.drop(columns=[config.TARGET]), df[config.TARGET].to_numpy()
