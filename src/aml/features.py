import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer

from .constants import SEED



def feature_engineering_spearman(
    x_train: pd.DataFrame,
    y_train: pd.Series | pd.DataFrame,
    top_k_corr: int = 200,
    rf_keep: int = 200,
    rf_n_estimators: int = 1000,
    rf_max_depth: int | None = None,
    rf_min_samples_leaf: int = 1,
    rf_max_features: str = "sqrt",
) -> list[int]:
    """Select features with Spearman target correlation then RF importance."""
    x_train = pd.DataFrame(x_train).copy()
    y_train = pd.Series(np.asarray(y_train).reshape(-1), index=x_train.index)

    med = x_train.median(axis=0)
    x_train_imp = x_train.fillna(med)

    mean = x_train_imp.mean()
    std = x_train_imp.std(ddof=0)
    x_train_scaled = (x_train_imp - mean) / std

    x_train_knn = pd.DataFrame(
        KNNImputer(n_neighbors=1, weights="distance").fit_transform(x_train_scaled),
        columns=x_train.columns,
        index=x_train.index,
    )

    spearman = x_train_knn.corrwith(y_train, method="spearman").abs()
    top_features = spearman.nlargest(top_k_corr).index
    x_train_decorr = x_train_knn.loc[:, top_features]

    rf = RandomForestRegressor(
        n_estimators=rf_n_estimators,
        max_depth=rf_max_depth,
        min_samples_leaf=rf_min_samples_leaf,
        max_features=rf_max_features,
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(x_train_decorr, y_train)

    importances = pd.Series(rf.feature_importances_, index=x_train_decorr.columns).sort_values(ascending=False)
    if rf_keep <= 0:
        return importances.index.tolist()
    return importances.head(min(rf_keep, len(importances))).index.tolist()
