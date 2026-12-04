"""
Load the transaction data: download once, verify it, remove exact duplicates.

Why remove duplicates?
The raw file has 1,081 rows that are exact copies of another row. If one copy
lands in training and the other in the test set, the model is scored on a
transaction it has already seen — the same leak that inflated version 1 of
this project. Dropping them before splitting closes that door.
"""

import hashlib
import urllib.request

import pandas as pd

from fraud import config


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(path=config.RAW_CSV, url=config.DATA_URL, expected_sha=config.DATA_SHA256):
    """Download the CSV if it isn't cached locally, then verify its checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading dataset to {path} ...")
        urllib.request.urlretrieve(url, path)
    actual = _sha256(path)
    if expected_sha and actual != expected_sha:
        raise ValueError(
            f"Checksum mismatch for {path}: expected {expected_sha}, got {actual}. "
            "Delete the file and re-run to download a clean copy."
        )
    return path


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows, keeping the first occurrence in time order."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def load(path=None) -> pd.DataFrame:
    """Return the cleaned, time-ordered transaction table."""
    path = download() if path is None else path
    df = pd.read_csv(path)
    df = df.sort_values(config.TIME_COL, kind="stable").reset_index(drop=True)
    return deduplicate(df)
