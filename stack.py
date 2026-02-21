import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cross-validation for the AML stacking model.")
    parser.add_argument("--data-dir", default="data", help="Directory containing X_train.csv, y_train.csv and X_test.csv")
    parser.add_argument("--splits", type=int, default=10, help="Number of CV folds")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    from aml.workflows import run_cv_stacking

    run_cv_stacking(data_dir=args.data_dir, n_splits=args.splits)
