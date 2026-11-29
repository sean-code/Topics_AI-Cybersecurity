from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DROP_COLS = {"id", "label", "attack_cat"}


@dataclass
class PreparedDataset:
    X_train: np.ndarray
    y_train_cls: np.ndarray
    y_train_bin: np.ndarray
    attack_train: np.ndarray

    X_val: np.ndarray
    y_val_cls: np.ndarray
    y_val_bin: np.ndarray
    attack_val: np.ndarray

    X_val_normal: np.ndarray

    X_test: np.ndarray
    y_test_cls: np.ndarray
    y_test_bin: np.ndarray
    attack_test: np.ndarray

    class_to_idx: Dict[str, int]
    idx_to_class: Dict[int, str]
    feature_names: List[str]
    withheld_categories: List[str]


def normalize_attack_cat(df: pd.DataFrame) -> pd.Series:
    if "attack_cat" in df.columns:
        cats = df["attack_cat"].fillna("Normal").astype(str).str.strip()
        cats = cats.replace({"": "Normal", "nan": "Normal", "None": "Normal"})
        return cats
    if "label" in df.columns:
        return np.where(df["label"] == 0, "Normal", "Attack")
    raise ValueError("Dataset must contain 'attack_cat' or 'label'.")


def _clean_numeric_frame(df: pd.DataFrame, numeric_cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)
    return out


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def prepare_unsw_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_fraction: float = 0.15,
    seed: int = 42,
    withheld_categories: Optional[Sequence[str]] = None,
) -> PreparedDataset:
    withheld = [c.strip() for c in (withheld_categories or [])]
    withheld_set = set(withheld)

    train_cats = normalize_attack_cat(train_df)
    test_cats = normalize_attack_cat(test_df)

    train_bin = (
        train_df["label"].astype(int).to_numpy()
        if "label" in train_df.columns
        else (train_cats != "Normal").astype(int).to_numpy()
    )
    test_bin = (
        test_df["label"].astype(int).to_numpy()
        if "label" in test_df.columns
        else (test_cats != "Normal").astype(int).to_numpy()
    )

    feature_cols = [c for c in train_df.columns if c not in DROP_COLS]
    missing_in_test = [c for c in feature_cols if c not in test_df.columns]
    if missing_in_test:
        raise ValueError(f"Test set missing expected feature columns: {missing_in_test}")

    X_raw_train = train_df[feature_cols].copy()
    X_raw_test = test_df[feature_cols].copy()

    categorical_cols = [
        c for c in feature_cols
        if X_raw_train[c].dtype == object or str(X_raw_train[c].dtype) == "category"
    ]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    X_raw_train = _clean_numeric_frame(X_raw_train, numeric_cols)
    X_raw_test = _clean_numeric_frame(X_raw_test, numeric_cols)

    # Split official train into train + validation BEFORE fitting preprocessors
    indices = np.arange(len(X_raw_train))
    tr_idx, val_idx = train_test_split(
        indices,
        test_size=val_fraction,
        random_state=seed,
        stratify=train_cats.to_numpy(),
    )

    # Withhold selected attack categories from supervised training rows
    tr_cats_all = train_cats.to_numpy()[tr_idx]
    keep_supervised_mask = np.array([c not in withheld_set for c in tr_cats_all])
    sup_tr_idx = tr_idx[keep_supervised_mask]

    known_classes = sorted(set(train_cats.to_numpy()[sup_tr_idx].tolist()) - withheld_set)
    if "Normal" not in known_classes:
        known_classes = ["Normal"] + [c for c in known_classes if c != "Normal"]

    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(known_classes)}
    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}
    unknown_cls_idx = len(known_classes)

    def encode_targets(cats_arr: np.ndarray) -> np.ndarray:
        return np.array([class_to_idx.get(c, unknown_cls_idx) for c in cats_arr], dtype=np.int64)

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    preprocessor.fit(X_raw_train.iloc[sup_tr_idx])

    X_train = preprocessor.transform(X_raw_train.iloc[sup_tr_idx]).astype(np.float32)
    X_val = preprocessor.transform(X_raw_train.iloc[val_idx]).astype(np.float32)
    X_test = preprocessor.transform(X_raw_test).astype(np.float32)

    val_cats_arr = train_cats.to_numpy()[val_idx]
    val_normal_mask = val_cats_arr == "Normal"
    X_val_normal = X_val[val_normal_mask]

    try:
        feat_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feat_names = [f"f_{i}" for i in range(X_train.shape[1])]

    return PreparedDataset(
        X_train=X_train,
        y_train_cls=encode_targets(train_cats.to_numpy()[sup_tr_idx]),
        y_train_bin=train_bin[sup_tr_idx],
        attack_train=train_cats.to_numpy()[sup_tr_idx],
        X_val=X_val,
        y_val_cls=encode_targets(val_cats_arr),
        y_val_bin=train_bin[val_idx],
        attack_val=val_cats_arr,
        X_val_normal=X_val_normal,
        X_test=X_test,
        y_test_cls=encode_targets(test_cats.to_numpy()),
        y_test_bin=test_bin,
        attack_test=test_cats.to_numpy(),
        class_to_idx=class_to_idx,
        idx_to_class=idx_to_class,
        feature_names=feat_names,
        withheld_categories=withheld,
    )


def save_prepared_dataset(prepared: PreparedDataset, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "unsw_prepared.npz",
        X_train=prepared.X_train,
        y_train_cls=prepared.y_train_cls,
        y_train_bin=prepared.y_train_bin,
        attack_train=prepared.attack_train,
        X_val=prepared.X_val,
        y_val_cls=prepared.y_val_cls,
        y_val_bin=prepared.y_val_bin,
        attack_val=prepared.attack_val,
        X_val_normal=prepared.X_val_normal,
        X_test=prepared.X_test,
        y_test_cls=prepared.y_test_cls,
        y_test_bin=prepared.y_test_bin,
        attack_test=prepared.attack_test,
    )
    meta = {
        "input_dim": int(prepared.X_train.shape[1]),
        "num_known_classes": int(len(prepared.class_to_idx)),
        "class_to_idx": prepared.class_to_idx,
        "idx_to_class": {str(k): v for k, v in prepared.idx_to_class.items()},
        "withheld_categories": prepared.withheld_categories,
        "feature_count": len(prepared.feature_names),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def run_preprocessing_cli(
    raw_dir: Path = Path("data/raw"),
    train_file: str = "UNSW_NB15_training-set.csv",
    test_file: str = "UNSW_NB15_testing-set.csv",
    out_dir: Path = Path("data/processed"),
    val_fraction: float = 0.15,
    seed: int = 42,
    withheld_categories: Optional[List[str]] = None,
) -> Tuple[PreparedDataset, Path]:
    train_df = pd.read_csv(raw_dir / train_file)
    test_df = pd.read_csv(raw_dir / test_file)
    prepared = prepare_unsw_splits(
        train_df=train_df,
        test_df=test_df,
        val_fraction=val_fraction,
        seed=seed,
        withheld_categories=withheld_categories,
    )
    save_prepared_dataset(prepared, out_dir)
    return prepared, out_dir / "unsw_prepared.npz"


if __name__ == "__main__":
    prep, saved_path = run_preprocessing_cli(
        withheld_categories=["Analysis", "Backdoor"],
    )
    print(f"Saved processed arrays to: {saved_path}")
    print(f"X_train: {prep.X_train.shape}, X_val: {prep.X_val.shape}, X_test: {prep.X_test.shape}")
    print(f"Known classes ({len(prep.class_to_idx)}): {prep.class_to_idx}")
    print(f"Withheld categories: {prep.withheld_categories}")