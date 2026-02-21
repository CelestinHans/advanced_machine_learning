from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RationalQuadratic, WhiteKernel
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import NuSVR
from sklearn.tree import DecisionTreeRegressor

from .constants import SEED
from .features import feature_engineering_spearman


class LabelColumnSelector(BaseEstimator, TransformerMixin):
    """Compute and keep branch-specific features during fit."""

    def __init__(self, top_k_corr: int, rf_keep: int):
        self.top_k_corr = top_k_corr
        self.rf_keep = rf_keep

    def fit(self, x, y=None):
        self.columns_ = list(
            feature_engineering_spearman(
                x_train=x,
                y_train=y,
                top_k_corr=self.top_k_corr,
                rf_keep=self.rf_keep,
            )
        )
        missing = [col for col in self.columns_ if col not in x.columns]
        if missing:
            raise ValueError(f"Missing columns in X (first few): {missing[:5]}")
        return self

    def transform(self, x):
        return x.loc[:, self.columns_]



def build_svr_branch() -> Pipeline:
    return Pipeline(
        [
            ("sel", LabelColumnSelector(top_k_corr=202, rf_keep=173)),
            ("scale", StandardScaler()),
            ("impute", KNNImputer(n_neighbors=2, weights="distance")),
            ("model", NuSVR(nu=0.5, kernel="rbf", C=55, gamma="auto")),
        ]
    )



def build_hgbr_branch() -> Pipeline:
    return Pipeline(
        [
            ("sel", LabelColumnSelector(top_k_corr=197, rf_keep=168)),
            ("scale", StandardScaler()),
            ("impute", KNNImputer(n_neighbors=2, weights="distance")),
            ("model", HistGradientBoostingRegressor()),
        ]
    )



def build_gpr_branch() -> Pipeline:
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RationalQuadratic(length_scale=1.0, alpha=1.0) + WhiteKernel(
        noise_level=1e-3, noise_level_bounds=(1e-6, 1e1)
    )
    return Pipeline(
        [
            ("sel", LabelColumnSelector(top_k_corr=197, rf_keep=168)),
            ("scale", RobustScaler()),
            ("impute", KNNImputer(n_neighbors=2, weights="distance")),
            (
                "model",
                GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=1e-6,
                    normalize_y=True,
                    n_restarts_optimizer=2,
                    random_state=SEED,
                ),
            ),
        ]
    )



def build_abr_branch() -> Pipeline:
    return Pipeline(
        [
            ("sel", LabelColumnSelector(top_k_corr=197, rf_keep=160)),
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



def build_etr_branch() -> Pipeline:
    return Pipeline(
        [
            ("sel", LabelColumnSelector(top_k_corr=197, rf_keep=160)),
            ("scale", StandardScaler()),
            ("impute", KNNImputer(n_neighbors=2, weights="distance")),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=1000,
                    max_depth=None,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
