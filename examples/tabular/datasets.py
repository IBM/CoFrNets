# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""The UCI classification datasets used in this example: downloaded once, cached in data/."""

import os
import urllib.request

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

# name: UCI dataset id, target column, and columns that are not features
DATASETS = {
    # https://archive.ics.uci.edu/dataset/107/waveform+database+generator+version+1
    'waveform': dict(uci_id=107, target='class', drop=[]),
    # https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
    'magic': dict(uci_id=159, target='class', drop=[]),
    # https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
    'credit': dict(uci_id=350, target='Y', drop=['ID']),
}


def download(name):
    """Downloads dataset `name` as CSV, unless it is already cached, and returns its path."""
    path = os.path.join(DATA_DIR, f'{name}.csv')
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        url = f"https://archive.ics.uci.edu/static/public/{DATASETS[name]['uci_id']}/data.csv"
        print(f"downloading {url}")
        # Download to a unique file and rename it, so that an interrupted download is not
        # cached and concurrent runs do not interfere
        part = f'{path}.{os.getpid()}.part'
        urllib.request.urlretrieve(url, part)
        os.replace(part, path)
    return path


def load(name):
    """Loads dataset `name`.

    Returns:
        A tuple (X, y, feature_names, class_names): (n, n_features) float32 features, (n,) int64
        class indices into class_names, and the column and class names.

    Raises:
        ValueError: If `name` is not in `DATASETS`.
    """
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(DATASETS)}")
    info = DATASETS[name]
    df = pd.read_csv(download(name)).drop(columns=info['drop'])
    labels = df.pop(info['target']).astype(str)
    class_names, y = np.unique(labels, return_inverse=True)
    return (df.to_numpy(np.float32), y.astype(np.int64), list(df.columns),
            [str(c) for c in class_names])
