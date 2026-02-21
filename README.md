# Advanced Machine Learning (ETH Zurich, Fall 2025)

This repository contains our final project for the **Advanced Machine Learning** course at **ETH Zurich (Fall 2025)**.

The project was part of a **Kaggle competition** involving all course students. Our team finished **3rd out of 136 teams**, with a **public score around R² = 0.78**.

## Project Summary

We built a full regression pipeline with outlier removal, feature selection, robust preprocessing, and stacked ensembling.

### 1. Outlier Removal

We first removed outliers before model training:

- temporary median imputation
- standard scaling
- PCA projection to 2 dimensions
- Isolation Forest on the 2D embedding

This removed approximately **4.7%** of training samples.

### 2. Feature Selection

We combined statistical and model-based selection:

- rank features by absolute **Spearman correlation** with the target
- keep the top informative subset (around **200** features)
- refine with **RandomForest feature importances**
- keep the strongest final subset (around **180** features)

### 3. Preprocessing

For each model branch:

- standardization using training-set statistics
- missing value handling with **KNN imputation (k=2)**

KNN imputation preserved local structure better than simple median imputation in our experiments.

### 4. Ensemble Modeling

We used a stacking strategy with complementary regressors.

Core models in this cleaned codebase:

- Support Vector Regressor (SVR)
- Gaussian Process Regressor (RationalQuadratic + White kernels)
- HistGradientBoosting Regressor
- ExtraTrees Regressor

During the competition, we also tested other learners (including XGBoost, LightGBM, KNN, and MLP). They were slightly less effective in our final setup.

The meta-learner combines base model predictions with a linear model (LinearRegression in this repository; ElasticNet was also tested during the project).

### 5. Validation Strategy

We evaluated performance with **10-fold cross-validation**, reporting mean R² and standard deviation on validation folds.

## Repository Structure

### Top-level files

- `main.py`: entry point for final training + test prediction export.
- `stack.py`: entry point for cross-validation of the stacking setup.
- `requirements.txt`: Python dependencies.
- `pyproject.toml`: package configuration (src-layout).
- `.gitignore`: ignores caches and generated artifacts.

### Data

- `data/X_train.csv`: training features.
- `data/y_train.csv`: training targets.
- `data/X_test.csv`: test features.

### Source package (`src/aml/`)

- `src/aml/constants.py`: global constants (seed, contamination rate).
- `src/aml/io.py`: dataset loading utilities.
- `src/aml/outliers.py`: outlier detection/removal logic.
- `src/aml/preprocessing.py`: preprocessing pipeline orchestration.
- `src/aml/features.py`: Spearman + RandomForest feature selection.
- `src/aml/estimators.py`: branch pipelines and model builders.
- `src/aml/workflows.py`: high-level training/CV workflows used by scripts.
- `src/aml/__init__.py`: package marker.

### Tuning scripts (`scripts/tuning/`)

These scripts are used to benchmark individual model families and hyperparameter ranges:

- `scripts/tuning/SVR.py`
- `scripts/tuning/HGBR.py`
- `scripts/tuning/GPR.py`
- `scripts/tuning/ABR.py`
- `scripts/tuning/ETR.py`
- `scripts/tuning/LGBM.py`
- `scripts/tuning/common.py` (shared helpers for tuning scripts)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

## Usage

Run final training + prediction:

```bash
python main.py --data-dir data --output submission.csv
```

Run 10-fold CV:

```bash
python stack.py --data-dir data --splits 10
```

Run one tuning script (example):

```bash
python scripts/tuning/SVR.py
```
