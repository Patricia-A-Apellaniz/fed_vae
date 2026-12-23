"""Synthetic regression checks for independent client partitions."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_utils import load_data

with tempfile.TemporaryDirectory() as temp:
    os.chdir(temp)
    Path('data').mkdir()
    pd.DataFrame({'BMI': np.arange(1000) + 0.5,
                  'Diabetes': np.arange(1000) % 2,
                  'row_id': np.arange(1000)}).to_csv('data/3_data.csv', index=False)
    for iid in (True, False):
        for nodes in (1, 2, 3):
            train, val, *_ = load_data('3', (101,) * nodes, iid, 21)
            assert [len(x) for x in train] == [101] * nodes
            assert [len(x) for x in val] == [21] * nodes
            partitions = [set(x.row_id) for x in train + val]
            assert all(not a.intersection(b) for i, a in enumerate(partitions) for b in partitions[i+1:])
print('Synthetic partition disjointness: PASS')
