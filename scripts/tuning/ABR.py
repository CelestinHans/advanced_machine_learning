import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import SEED, load_processed_data
from aml.features import feature_engineering_spearman


if __name__ == "__main__":
    x_train, y_train, _ = load_processed_data()

    top_k_corr = 210
    rf_keep = 180

    final_cols = feature_engineering_spearman(
        x_train=x_train,
        y_train=y_train,
        top_k_corr=top_k_corr,
        rf_keep=rf_keep,
    )

    x_train_feat = x_train[final_cols].copy()
    y_train_feat = pd.DataFrame(y_train)

    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("impute", KNNImputer(n_neighbors=2, weights="distance")),
            (
                "model",
                AdaBoostRegressor(
                    estimator=DecisionTreeRegressor(max_depth=15, min_samples_leaf=5, random_state=SEED),
                    n_estimators=600,
                    learning_rate=0.03,
                    loss="square",
                    random_state=SEED,
                ),
            ),
        ]
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_scores = []
    for tr_idx, te_idx in kf.split(x_train_feat):
        x_tr, x_te = x_train_feat.iloc[tr_idx], x_train_feat.iloc[te_idx]
        y_tr, y_te = y_train_feat.iloc[tr_idx], y_train_feat.iloc[te_idx]

        pipe.fit(x_tr, y_tr.values.ravel())
        y_hat = pipe.predict(x_te)
        fold_scores.append(r2_score(y_te, y_hat))
        print("end of split")

    print(float(np.mean(fold_scores)), float(np.std(fold_scores, ddof=1)))
    print("top_k_corr:", top_k_corr, "rf_keep:", rf_keep)
    print("######")
