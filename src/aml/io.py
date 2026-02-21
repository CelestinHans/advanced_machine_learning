from pathlib import Path

import pandas as pd



def load_competition_data(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw competition files from the given data directory."""
    base = Path(data_dir)
    x_train = pd.read_csv(base / "X_train.csv", skiprows=1, header=None)
    y_train = pd.read_csv(base / "y_train.csv", skiprows=1, header=None)
    x_test = pd.read_csv(base / "X_test.csv", skiprows=1, header=None)
    return x_train, y_train, x_test
