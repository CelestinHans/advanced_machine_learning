import pandas as pd

from .constants import OUTLIER_CONTAMINATION
from .outliers import remove_outliers_if



def preprocess(
    x_train_df: pd.DataFrame,
    x_test_df: pd.DataFrame,
    y_train_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Run the same preprocessing as the original project code."""
    x_train = x_train_df.iloc[:, 1:]
    y_train = y_train_df.iloc[:, 1:]
    x_test = x_test_df.iloc[:, 1:]

    std = x_train.std(ddof=0)
    kept_cols = std[std > 1e-7].index
    x_train = x_train.loc[:, kept_cols]
    x_test = x_test.loc[:, kept_cols]

    return remove_outliers_if(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        contamination=OUTLIER_CONTAMINATION,
    )
