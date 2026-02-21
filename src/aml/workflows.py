from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from .constants import SEED
from .estimators import build_abr_branch, build_etr_branch, build_hgbr_branch, build_svr_branch
from .io import load_competition_data
from .preprocessing import preprocess



def _load_ready_data(data_dir: str | Path):
    x_train_df, y_train_df, x_test_df = load_competition_data(data_dir=data_dir)
    return preprocess(x_train_df=x_train_df, x_test_df=x_test_df, y_train_df=y_train_df)



def fit_predict_stacking(data_dir: str | Path = "data", output_csv: str | Path = "submission2.csv") -> None:
    """Train the final stacking model and write test predictions."""
    x_train, y_train, x_test = _load_ready_data(data_dir=data_dir)

    model = StackingRegressor(
        estimators=[
            ("svr", build_svr_branch()),
            ("hgb", build_hgbr_branch()),
            ("etr", build_etr_branch()),
            ("abr", build_abr_branch()),
        ],
        final_estimator=LinearRegression(),
    )

    model.fit(x_train, y_train)
    y_hat = model.predict(x_test)

    table = pd.DataFrame({"id": np.arange(0, y_hat.shape[0]), "y": y_hat.flatten()})
    table.to_csv(output_csv, index=False)



def run_cv_stacking(data_dir: str | Path = "data", n_splits: int = 10) -> tuple[float, float]:
    """Run cross-validation for the current stacking setup."""
    x_train, y_train, _ = _load_ready_data(data_dir=data_dir)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_scores = []
    for tr_idx, te_idx in kf.split(x_train):
        x_tr, x_te = x_train.iloc[tr_idx], x_train.iloc[te_idx]
        y_tr, y_te = y_train.iloc[tr_idx], y_train.iloc[te_idx]

        model = StackingRegressor(
            estimators=[("svr", build_svr_branch()), ("hgb", build_hgbr_branch())],
            final_estimator=LinearRegression(),
        )

        model.fit(x_tr, y_tr.values.ravel())
        y_hat = model.predict(x_te)
        fold_scores.append(r2_score(y_te, y_hat))
        print("end of split")

    mean_r2 = float(np.mean(fold_scores))
    std_r2 = float(np.std(fold_scores, ddof=1))
    print(mean_r2, std_r2)
    print("######")
    return mean_r2, std_r2
