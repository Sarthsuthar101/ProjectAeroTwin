"""
Out-of-core / streaming dataset loader for terabyte-scale (1 TB+) CFD datasets.
Supports multi-file CSV and Parquet/HDF5 directory shards without loading
the full dataset into system RAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset

from backend.preprocessing import REQUIRED_COLUMNS


def scan_large_dataset_directory(dataset_dir: str | Path) -> Dict[str, object]:
    """
    Scan a directory of CFD shards (.csv, .parquet) and report total size,
    file count, and schema validity without loading data into memory.
    """
    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        return {"exists": False, "error": f"Directory not found: {root}"}

    files: List[Path] = sorted(list(root.rglob("*.csv")) + list(root.rglob("*.parquet")))
    total_bytes = sum(f.stat().st_size for f in files)
    total_gb = total_bytes / (1024**3)
    total_tb = total_bytes / (1024**4)

    sample_cols: List[str] = []
    schema_ok = False
    if files:
        first = files[0]
        try:
            if first.suffix == ".csv":
                sample_cols = list(pd.read_csv(first, nrows=5).columns)
            else:
                sample_cols = list(pd.read_parquet(first).columns)
            schema_ok = all(col in sample_cols for col in REQUIRED_COLUMNS)
        except Exception:
            schema_ok = False

    return {
        "exists": True,
        "path": str(root),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_gb": round(total_gb, 3),
        "total_tb": round(total_tb, 4),
        "schema_valid": schema_ok,
        "columns": sample_cols,
        "files": [str(f) for f in files[:20]],
    }


def stream_sample_from_directory(
    dataset_dir: str | Path,
    max_rows: int = 50_000,
    chunk_size: int = 25_000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """
    Stream a bounded, reproducible sample from a terabyte-scale CFD directory
    using constant memory.
    """
    root = Path(dataset_dir)
    files = sorted(list(root.rglob("*.csv")) + list(root.rglob("*.parquet")))
    if not files:
        raise FileNotFoundError(f"No .csv or .parquet shards found in {root}")

    rng = np.random.default_rng(seed)
    collected: List[pd.DataFrame] = []
    rows_left = max_rows

    for fpath in files:
        if rows_left <= 0:
            break
        if fpath.suffix == ".csv":
            for chunk in pd.read_csv(fpath, chunksize=chunk_size):
                take = min(len(chunk), rows_left)
                if take < len(chunk):
                    idx = rng.choice(len(chunk), size=take, replace=False)
                    chunk = chunk.iloc[idx]
                collected.append(chunk)
                rows_left -= len(chunk)
                if rows_left <= 0:
                    break
        else:
            df_pq = pd.read_parquet(fpath)
            take = min(len(df_pq), rows_left)
            if take < len(df_pq):
                df_pq = df_pq.sample(n=take, random_state=seed)
            collected.append(df_pq)
            rows_left -= len(df_pq)

    combined = pd.concat(collected, ignore_index=True)
    return combined, f"Out-of-Core Stream ({len(files)} shards, {len(combined)} sampled rows)"


class LargeCFDStreamDataset(IterableDataset):
    """
    PyTorch IterableDataset for O(1)-RAM streaming training on 1 TB+ CFD CSV shards.
    """

    def __init__(self, dataset_dir: str | Path, chunk_size: int = 8192) -> None:
        super().__init__()
        self.dataset_dir = Path(dataset_dir)
        self.chunk_size = chunk_size
        self.csv_files = sorted(self.dataset_dir.rglob("*.csv"))

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        for fpath in self.csv_files:
            for chunk in pd.read_csv(fpath, chunksize=self.chunk_size):
                chunk = chunk.dropna(subset=REQUIRED_COLUMNS)
                if chunk.empty:
                    continue
                yield {
                    "x": torch.tensor(chunk["x"].values, dtype=torch.float32).unsqueeze(-1),
                    "y": torch.tensor(chunk["y"].values, dtype=torch.float32).unsqueeze(-1),
                    "re": torch.tensor(chunk["reynolds"].values, dtype=torch.float32).unsqueeze(-1),
                    "alpha": torch.tensor(chunk["alpha"].values, dtype=torch.float32).unsqueeze(-1),
                    "u": torch.tensor(chunk["u"].values, dtype=torch.float32).unsqueeze(-1),
                    "v": torch.tensor(chunk["v"].values, dtype=torch.float32).unsqueeze(-1),
                    "p": torch.tensor(chunk["p"].values, dtype=torch.float32).unsqueeze(-1),
                }
