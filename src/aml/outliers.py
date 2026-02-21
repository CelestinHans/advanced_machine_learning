import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .constants import SEED



def remove_outliers_if(
    x_train: pd.DataFrame,
    y_train: pd.DataFrame | pd.Series,
    x_test: pd.DataFrame,
    contamination: float,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Remove outliers on train rows with Isolation Forest in a PCA latent space."""
    med = x_train.median(axis=0)
    x_train_imp = x_train.fillna(med)
    y_series = pd.Series(np.asarray(y_train).reshape(-1), index=x_train.index)

    x_train_std = StandardScaler().fit_transform(x_train_imp)
    x_proj = PCA(n_components=2, random_state=SEED).fit_transform(x_train_std)

    mask = IsolationForest(contamination=contamination, random_state=SEED).fit_predict(x_proj) == 1
    return x_train[mask], y_series[mask], x_test
