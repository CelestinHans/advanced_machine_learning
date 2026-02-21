import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVR

from common import SEED, load_processed_data
from aml.features import feature_engineering_spearman


# Best found: top_k_corr=202, rf_keep=173
TOP_K_CORR = 202
RF_KEEP = 173


if __name__ == "__main__":
    x_train, y_train, _ = load_processed_data()

    final_cols = feature_engineering_spearman(
        x_train=x_train,
        y_train=y_train,
        top_k_corr=TOP_K_CORR,
        rf_keep=RF_KEEP,
    )

    x_train_feat = x_train[final_cols].copy()
    y_train_feat = pd.DataFrame(y_train)

    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("impute", KNNImputer(n_neighbors=2, weights="distance")),
            ("model", NuSVR(nu=0.5, kernel="rbf", C=55, gamma="auto")),
        ]
    )

    kf = KFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_scores = []
    for tr_idx, te_idx in kf.split(x_train_feat):
        x_tr, x_te = x_train_feat.iloc[tr_idx], x_train_feat.iloc[te_idx]
        y_tr, y_te = y_train_feat.iloc[tr_idx], y_train_feat.iloc[te_idx]

        pipe.fit(x_tr, y_tr.values.ravel())
        y_hat = pipe.predict(x_te)
        fold_scores.append(r2_score(y_te, y_hat))
        print("end of split")

    print(float(sum(fold_scores) / len(fold_scores)), float(pd.Series(fold_scores).std(ddof=1)))
    print("######")
