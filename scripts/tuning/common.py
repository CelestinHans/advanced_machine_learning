from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aml.io import load_competition_data
from aml.preprocessing import preprocess


SEED = 25
np.random.seed(SEED)



def spaced_ints(start: int, stop: int, num: int) -> np.ndarray:
    """Return exactly `num` unique, evenly spaced integers in [start, stop]."""
    if start > stop:
        return np.array([], dtype=int)
    grid = np.arange(start, stop + 1)
    num = min(num, len(grid))
    chunks = np.array_split(grid, num)
    return np.array([chunk[len(chunk) // 2] for chunk in chunks], dtype=int)



def load_processed_data(data_dir: str = "data"):
    x_train_df, y_train_df, x_test_df = load_competition_data(data_dir=ROOT / data_dir)
    return preprocess(x_train_df=x_train_df, x_test_df=x_test_df, y_train_df=y_train_df)
