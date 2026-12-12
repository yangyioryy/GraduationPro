"""PTB-XL dataset helpers for the 500 Hz waveform release."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

DEFAULT_LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
TRAIN_FOLDS = tuple(range(1, 9))
VALID_FOLDS = (9,)
TEST_FOLDS = (10,)


def aggregate_diagnostic_labels(
    scp_codes: str | dict,
    statement_table: pd.DataFrame,
    labels: Sequence[str] = DEFAULT_LABELS,
) -> np.ndarray:
    """Map an SCP-code dictionary to an ordered multi-hot superclass vector."""
    if isinstance(scp_codes, str):
        try:
            scp_codes = ast.literal_eval(scp_codes)
        except (ValueError, SyntaxError):
            scp_codes = {}
    if not isinstance(scp_codes, dict):
        scp_codes = {}

    result = np.zeros(len(labels), dtype=np.float32)
    label_to_index = {name: i for i, name in enumerate(labels)}
    for code in scp_codes:
        if code not in statement_table.index:
            continue
        row = statement_table.loc[code]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        try:
            is_diagnostic = bool(float(row.get("diagnostic", 0) or 0))
        except (TypeError, ValueError):
            is_diagnostic = False
        superclass = row.get("diagnostic_class")
        if is_diagnostic and isinstance(superclass, str) and superclass in label_to_index:
            result[label_to_index[superclass]] = 1.0
    return result


def load_ptbxl_metadata(
    data_root: str | Path,
    labels: Sequence[str] = DEFAULT_LABELS,
    require_supported_label: bool = True,
) -> pd.DataFrame:
    """Read PTB-XL CSV metadata and attach resolved 500 Hz paths and labels."""
    root = Path(data_root).expanduser().resolve()
    database_path = root / "ptbxl_database.csv"
    statements_path = root / "scp_statements.csv"
    if not database_path.is_file() or not statements_path.is_file():
        raise FileNotFoundError(
            f"Expected ptbxl_database.csv and scp_statements.csv under {root}"
        )
    records_root = root / "records500"
    if not records_root.is_dir():
        raise FileNotFoundError(f"PTB-XL records500 directory not found: {records_root}")

    metadata = pd.read_csv(database_path)
    statements = pd.read_csv(statements_path, index_col=0)
    required = {"ecg_id", "patient_id", "strat_fold", "filename_hr", "scp_codes"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"PTB-XL database is missing columns: {sorted(missing)}")

    targets = [
        aggregate_diagnostic_labels(codes, statements, labels)
        for codes in metadata["scp_codes"].fillna("{}")
    ]
    metadata = metadata.copy()
    metadata["target"] = targets
    metadata["record_path"] = metadata["filename_hr"].map(
        lambda name: str((root / str(name).replace("\\", "/")).resolve())
    )
    for index, name in enumerate(labels):
        metadata[name] = np.asarray(targets, dtype=np.float32)[:, index]
    if require_supported_label:
        supported = np.asarray(targets, dtype=np.float32).sum(axis=1) > 0
        metadata = metadata.loc[supported].reset_index(drop=True)
    metadata["strat_fold"] = pd.to_numeric(metadata["strat_fold"], errors="raise").astype(int)
    return metadata


class PTBXLDataset(Dataset):
    """Lazily read and normalize PTB-XL waveforms from WFDB records."""

    def __init__(
        self,
        metadata: pd.DataFrame,
        samples: int = 5000,
        mode: str = "train",
        seed: int = 1234,
    ) -> None:
        if samples <= 0:
            raise ValueError("samples must be positive")
        if mode not in {"train", "valid", "test"}:
            raise ValueError("mode must be one of: train, valid, test")
        self.metadata = metadata.reset_index(drop=True)
        self.samples = int(samples)
        self.mode = mode
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int):
        try:
            import wfdb
        except ImportError as exc:
            raise RuntimeError(
                "WFDB is required to read PTB-XL records. Install it in the mssnet environment."
            ) from exc

        row = self.metadata.iloc[index]
        record_path = str(row["record_path"])
        signal, _ = wfdb.rdsamp(record_path)
        signal = np.asarray(signal, dtype=np.float32)
        if signal.ndim != 2:
            raise ValueError(f"Expected a 2-D WFDB signal, got shape {signal.shape}")
        if signal.shape[1] != 12 and signal.shape[0] == 12:
            signal = signal.T
        if signal.shape[1] != 12:
            raise ValueError(f"Expected 12 ECG leads, got signal shape {signal.shape}")
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

        # Per-lead z-score normalization; constant/near-constant leads stay finite.
        mean = signal.mean(axis=0, keepdims=True)
        std = signal.std(axis=0, keepdims=True)
        signal = (signal - mean) / np.maximum(std, 1e-6)
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

        length = signal.shape[0]
        if length > self.samples:
            if self.mode == "train":
                rng = np.random.default_rng(self.seed + int(row["ecg_id"]))
                start = int(rng.integers(0, length - self.samples + 1))
            else:
                start = (length - self.samples) // 2
            signal = signal[start : start + self.samples]
        elif length < self.samples:
            signal = np.pad(signal, ((0, self.samples - length), (0, 0)))

        inputs = torch.from_numpy(np.ascontiguousarray(signal.T, dtype=np.float32))
        targets = torch.as_tensor(np.asarray(row["target"], dtype=np.float32))
        record_id = int(row["ecg_id"])
        return inputs, targets, record_id


def create_dataloaders(
    data_root: str | Path,
    batch_size: int = 8,
    samples: int = 5000,
    num_workers: int = 0,
    seed: int = 1234,
    max_train_records: int | None = None,
    max_valid_records: int | None = None,
    max_test_records: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build deterministic official train/validation/test fold loaders."""
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    metadata = load_ptbxl_metadata(data_root)
    splits: list[DataLoader] = []
    for mode, folds, limit in (
        ("train", TRAIN_FOLDS, max_train_records),
        ("valid", VALID_FOLDS, max_valid_records),
        ("test", TEST_FOLDS, max_test_records),
    ):
        subset = metadata.loc[metadata["strat_fold"].isin(folds)].copy()
        subset = subset.sort_values("ecg_id").reset_index(drop=True)
        if limit is not None:
            if limit <= 0:
                raise ValueError(f"max_{mode}_records must be positive when supplied")
            subset = subset.iloc[:limit].copy()
        dataset = PTBXLDataset(subset, samples=samples, mode=mode, seed=seed)
        generator = torch.Generator().manual_seed(seed)
        splits.append(
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(mode == "train"),
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
                generator=generator,
            )
        )
    return tuple(splits)


# Compatibility with the former template's import name.
create_dataloader = create_dataloaders

