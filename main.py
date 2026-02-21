import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final AML stacking model and create submission file.")
    parser.add_argument("--data-dir", default="data", help="Directory containing X_train.csv, y_train.csv and X_test.csv")
    parser.add_argument("--output", default="submission2.csv", help="Output submission CSV path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    from aml.workflows import fit_predict_stacking

    fit_predict_stacking(data_dir=args.data_dir, output_csv=args.output)
