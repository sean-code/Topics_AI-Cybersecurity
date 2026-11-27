import argparse
from pathlib import Path
import pandas as pd


def summarize_split(df: pd.DataFrame, name: str) -> None:
    print(f"\n=== {name} ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")

    missing = df.isna().sum()
    missing_nonzero = missing[missing > 0]
    print(f"Columns with missing values: {len(missing_nonzero)}")
    if len(missing_nonzero) > 0:
        print(missing_nonzero.to_string())

    cat_cols = [c for c in ["proto", "service", "state"] if c in df.columns]
    for col in cat_cols:
        print(f"Unique '{col}' ({df[col].nunique()}): {df[col].value_counts().head(5).to_dict()}")

    if "label" in df.columns:
        print("\nBinary 'label' counts:")
        print(df["label"].value_counts(dropna=False).to_string())

    if "attack_cat" in df.columns:
        counts = df["attack_cat"].fillna("Normal").value_counts(dropna=False)
        print("\n'attack_cat' counts (including Normal):")
        print(counts.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect UNSW-NB15 train and test splits.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-file", type=str, default="UNSW_NB15_training-set.csv")
    parser.add_argument("--test-file", type=str, default="UNSW_NB15_testing-set.csv")
    args = parser.parse_args()

    train_path = args.raw_dir / args.train_file
    test_path = args.raw_dir / args.test_file

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing CSV(s). Checked: {train_path} (exists={train_path.exists()}), "
            f"{test_path} (exists={test_path.exists()})"
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    summarize_split(train_df, "Train Partition")
    summarize_split(test_df, "Test Partition")

    if "attack_cat" in train_df.columns and "attack_cat" in test_df.columns:
        train_cats = set(train_df["attack_cat"].fillna("Normal").unique())
        test_cats = set(test_df["attack_cat"].fillna("Normal").unique())
        print("\nCategories in test but not train:", sorted(test_cats - train_cats))
        print("Categories in train but not test:", sorted(train_cats - test_cats))


if __name__ == "__main__":
    main()