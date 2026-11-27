from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DROP_COLS = {"id", "label", "attack_cat"}


@dataclass
class ProcessedDataBundle:
    X_train: np.ndarray
    y_train_cls: np.ndarray
    y_train_bin: np.ndarray
    normal_train_mask: np.ndarray

    X_val: np.ndarray
    y_val_cls: np.ndarray
    y_val_bin: np.ndarray
    normal_val_mask: np.ndarray

    X_test: np.ndarray
    y_test_cls: np.ndarray
    y_test_bin: np.ndarray
    test_attack_cats: np.ndarray
    is_unseen_test_mask: np.ndarray

    label_to_idx: Dict[str, int]
    idx_to_label: Dict[int, str]
    feature_names: List[str]


def _normalize_attack_cat(df: pd.DataFrame) -> pd.Series:
    cats = df["attack_cat"].fillna("Normal").astype(str).str.strip()
    cats = cats.replace({"": "Normal", "nan": "Normal", "None": "Normal"})
    if "label" in df.columns:
        cats = np.where(df["label"] == 0, "Normal", cats)
    return pd.Series(cats, index=df.index)


def _clean_numeric_inf(df: pd.DataFrame, num_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in num_cols:
        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
        vals[~np.isfinite(vals)] = np.nan
        out[col] = vals
    return out


def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def prepare_unsw_splits(
    raw_dir: Path,
    train_file: str = "UNSW_NB15_training-set.csv",
    test_file: str = "UNSW_NB15_testing-set.csv",
    val_fraction: float = 0.15,
    withheld_categories: Optional[List[str]] = None,
    seed: int = 42,
    save_dir: Optional[Path] = None,
) -> ProcessedDataBundle:
    withheld = set(withheld_categories or ["Analysis", "Backdoor"])

    train_raw = pd.read_csv(raw_dir / train_file)
    test_raw = pd.read_csv(raw_dir / test_file)

    train_cats = _normalize_attack_cat(train_raw)
    test_cats = _normalize_attack_cat(test_raw)

    feature_cols = [c for c in train_raw.columns if c not in DROP_COLS]
    cat_cols = [c for c in feature_cols if train_raw[c].dtype == "object" or str(train_raw[c].dtype) == "category"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    train_clean = _clean_numeric_inf(train_raw[feature_cols], num_cols)
    test_clean = _clean_numeric_inf(test_raw[feature_cols], num_cols)

    # Filter withheld attack categories out of the training/validation pool only
    keep_mask = ~train_cats.isin(withheld)
    pool_df = train_clean.loc[keep_mask].reset_index(drop=True)
    pool_cats = train_cats.loc[keep_mask].reset_index(drop=True)
    pool_bin = (pool_cats != "Normal").astype(np.int64).to_numpy()

    known_classes = sorted(pool_cats.unique().tolist())
    label_to_idx = {label: idx for idx, label in enumerate(known_classes)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    pool_cls = pool_cats.map(label_to_idx).to_numpy(dtype=np.int64)

    X_tr_df, X_va_df, y_tr_cls, y_va_cls, y_tr_bin, y_va_bin, cats_tr, cats_va = train_test_split(
        pool_df,
        pool_cls,
        pool_bin,
        pool_cats,
        test_size=val_fraction,
        random_state=seed,
        stratify=pool_cls,
    )

    preprocessor = build_preprocessor(num_cols=num_cols, cat_cols=cat_cols)
    X_train = preprocessor.fit_transform(X_tr_df).astype(np.float32)
    X_val = preprocessor.transform(X_va_df).astype(np.float32)
    X_test = preprocessor.transform(test_clean).astype(np.float32)

    test_cats_arr = test_cats.to_numpy()
    y_test_bin = (test_cats_arr != "Normal").astype(np.int64)
    # Unseen test samples belong to withheld categories (-1 in known multi-class index)
    y_test_cls = np.array([label_to_idx.get(c, -1) for c in test_cats_arr], dtype=np.int64)
    is_unseen_test_mask = np.isin(test_cats_arr, list(withheld))

    normal_train_mask = cats_tr.to_numpy() == "Normal"
    normal_val_mask = cats_va.to_numpy() == "Normal"

    feature_names = list(preprocessor.get_feature_names_out())
    

    bundle = ProcessedDataBundle(
        X_train=X_train,
        y_train_cls=y_tr_cls,
        y_train_bin=y_tr_bin,
        normal_train_mask=normal_train_mask,
        X_val=X_val,
        y_val_cls=y_va_cls,
        y_val_bin=y_va_bin,
        normal_val_mask=normal_val_mask,
        X_test=X_test,
        y_test_cls=y_test_cls,
        y_test_bin=y_test_bin,
        test_attack_cats=test_cats_arr,
        is_unseen_test_mask=is_unseen_test_mask,
        label_to_idx=label_to_idx,
        idx_to_label=idx_to_label,
        feature_names=feature_names,
    )

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_dir / f"unsw_processed_seed{seed}.npz",
            X_train=bundle.X_train,
            y_train_cls=bundle.y_train_cls,
            y_train_bin=bundle.y_train_bin,
            normal_train_mask=bundle.normal_train_mask,
            X_val=bundle.X_val,
            y_val_cls=bundle.y_val_cls,
            y_val_bin=bundle.y_val_bin,
            normal_val_mask=bundle.normal_val_mask,
            X_test=bundle.X_test,
            y_test_cls=bundle.y_test_cls,
            y_test_bin=bundle.y_test_bin,
            test_attack_cats=bundle.test_attack_cats,
            is_unseen_test_mask=bundle.is_unseen_test_mask,
        )
        joblib.dump(
            {
                "preprocessor": preprocessor,
                "label_to_idx": label_to_idx,
                "idx_to_label": idx_to_label,
                "feature_names": feature_names,
                "num_cols": num_cols,
                "cat_cols": cat_cols,
                "withheld_categories": sorted(withheld),
            },
            save_dir / f"preprocessor_seed{seed}.joblib",
        )

    return bundle
