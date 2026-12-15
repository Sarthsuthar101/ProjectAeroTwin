"""
Data preprocessing, cleaning, validation, feature engineering, and splitting
for ProjectAeroTwin CFD & PINN datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


REQUIRED_COLUMNS = ["x", "y", "reynolds", "alpha", "u", "v", "p"]


def validate_cfd_dataframe(df: pd.DataFrame) -> Tuple[bool, str]:
    """Validate schema and physical sanity of CFD dataframe."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return False, f"Missing required columns: {missing}"
    if len(df) < 20:
        return False, "Dataset has fewer than 20 rows."
    if (df["reynolds"] <= 0).any():
        return False, "Reynolds number must be strictly positive."
    return True, "Dataset schema and physical bounds validated."


def clean_cfd_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, infinite entries, and extreme numerical outliers."""
    cleaned = df.copy()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)

    # Remove extreme non-physical outliers (> 6 std from mean on flow fields)
    for col in ["u", "v", "p"]:
        std = cleaned[col].std()
        if std > 1e-8:
            mean = cleaned[col].mean()
            cleaned = cleaned[(cleaned[col] - mean).abs() <= 6.0 * std]

    return cleaned.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add aerodynamic derived features: velocity magnitude, log10(Re), alpha_rad."""
    feat = df.copy()
    feat["velocity_mag"] = np.sqrt(feat["u"] ** 2 + feat["v"] ** 2)
    feat["log_reynolds"] = np.log10(np.clip(feat["reynolds"], 1.0, None))
    feat["alpha_rad"] = np.deg2rad(feat["alpha"])
    return feat


def preprocess_cfd_dataframe(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
    save_processed: bool = True,
) -> Dict[str, object]:
    """
    Full preprocessing pipeline: validate -> clean -> engineer -> split -> scale.
    """
    is_valid, msg = validate_cfd_dataframe(df)
    if not is_valid:
        raise ValueError(msg)

    cleaned = clean_cfd_dataframe(df)
    featured = engineer_features(cleaned)

    train_df, val_df = train_test_split(featured, test_size=test_size, random_state=seed)

    scaler = StandardScaler()
    feature_cols = ["x", "y", "log_reynolds", "alpha_rad"]
    scaler.fit(train_df[feature_cols])

    if save_processed:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(PROCESSED_DIR / "train_split.csv", index=False)
        val_df.to_csv(PROCESSED_DIR / "val_split.csv", index=False)

    return {
        "train_df": train_df.reset_index(drop=True),
        "val_df": val_df.reset_index(drop=True),
        "full_df": featured,
        "scaler": scaler,
        "summary": {
            "raw_rows": len(df),
            "cleaned_rows": len(cleaned),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
        },
    }


def process_uploaded_cfd_csv(
    raw_bytes: bytes,
    dest_path: Path,
    chunk_size: int = 100_000,
) -> Dict[str, object]:
    """
    Save an uploaded CFD CSV (up to 500 MB), automatically remove null/NaN/Inf rows
    in chunks, map OpenFOAM columns if present, and validate schema.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tmp.csv")
    tmp_path.write_bytes(raw_bytes)

    cleaned_chunks = []
    total_raw = 0
    total_kept = 0

    try:
        for chunk in pd.read_csv(tmp_path, chunksize=chunk_size):
            total_raw += len(chunk)
            rename_map = {
                "Points:0": "x",
                "Points:1": "y",
                "U:0": "u",
                "U:1": "v",
                "p": "p",
            }
            chunk = chunk.rename(columns={k: v for k, v in rename_map.items() if k in chunk.columns})
            if "reynolds" not in chunk.columns:
                chunk["reynolds"] = 1e6
            if "alpha" not in chunk.columns:
                chunk["alpha"] = 0.0

            chunk = chunk.replace([np.inf, -np.inf], np.nan)
            available_req = [c for c in REQUIRED_COLUMNS if c in chunk.columns]
            chunk = chunk.dropna(subset=available_req)
            if "reynolds" in chunk.columns:
                chunk = chunk[chunk["reynolds"] > 0]

            total_kept += len(chunk)
            if not chunk.empty:
                cleaned_chunks.append(chunk)
    finally:
        tmp_path.unlink(missing_ok=True)

    if not cleaned_chunks:
        raise ValueError("Uploaded CSV has no valid non-null rows.")

    df_clean = pd.concat(cleaned_chunks, ignore_index=True)
    ok, msg = validate_cfd_dataframe(df_clean)
    if not ok:
        raise ValueError(msg)

    df_clean.to_csv(dest_path, index=False)
    return {
        "raw_rows": total_raw,
        "kept_rows": total_kept,
        "nulls_removed": total_raw - total_kept,
        "dest_path": str(dest_path),
    }
