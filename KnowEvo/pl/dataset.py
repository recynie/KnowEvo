from __future__ import annotations

import json
import random
from pathlib import Path

from torch.utils.data import DataLoader, Dataset, Subset


class BrendaPromptDataset(Dataset):
    """Yield (record, sequence) pairs from a BRENDA JSON file indexed by ID."""

    def __init__(self, json_path: str | Path):
        self.json_path = Path(json_path)
        with self.json_path.open(encoding="utf-8") as handle:
            records = json.load(handle)

        if not isinstance(records, dict):
            raise TypeError("Expected a JSON object mapping record IDs to records.")

        try:
            self._ids = sorted(records, key=int)
        except ValueError:
            self._ids = sorted(records)
        self._records = [records[item_id] for item_id in self._ids]

    def subset_by_id(self, ids: list[str]) -> Subset:
        index = {record_id: i for i, record_id in enumerate(self._ids)}
        try:
            return Subset(self, [index[record_id] for record_id in ids])
        except KeyError as exc:
            raise ValueError(f"Dataset is missing record {exc.args[0]!r} required by the experiment split") from exc

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> tuple[dict, str]:
        record = self._records[idx]
        sequence = record["sequence"]
        record["id"] = self._ids[idx]
        return record, sequence


def split_indices(total: int, n_train: int, n_test: int = 0, n_val: int = 0, *, seed: int = 42):
    """Randomly sample disjoint (train, test, val) index lists from [0, total)."""
    if n_train < 0 or n_test < 0 or n_val < 0:
        raise ValueError("n_train, n_test, and n_val must be non-negative integers.")
    if n_train + n_test + n_val > total:
        raise ValueError(
            f"Requested split sizes sum to {n_train + n_test + n_val}, exceeding total size {total}."
        )

    rng = random.Random(seed)
    indices = list(range(total))
    rng.shuffle(indices)

    t_start, t_end = 0, n_train
    train_idxs = indices[t_start:t_end]

    s_start, s_end = t_end, t_end + n_test
    test_idxs = indices[s_start:s_end]

    v_start, v_end = s_end, s_end + n_val
    val_idxs = indices[v_start:v_end]

    return train_idxs, test_idxs, val_idxs


def make_dataloaders(
    json_path: str | Path,
    *,
    n_train: int,
    n_test: int = 0,
    n_val: int = 0,
    seed: int = 42,
    batch_size_train: int = 1,
    batch_size_eval: int = 1,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    drop_last_train: bool = False,
):
    """Build train/test/val DataLoaders and return (loaders, (train_set, val_set, test_set))."""
    dataset = BrendaPromptDataset(json_path)
    total = len(dataset)
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    train_idxs, test_idxs, val_idxs = split_indices(total, n_train, n_test, n_val, seed=seed)

    train_set = Subset(dataset, train_idxs)
    test_set = Subset(dataset, test_idxs) if n_test > 0 else None
    val_set = Subset(dataset, val_idxs) if n_val > 0 else None

    loaders = {}
    loaders["train"] = DataLoader(
        train_set,
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        drop_last=drop_last_train,
    )
    if test_set is not None:
        loaders["test"] = DataLoader(
            test_set,
            batch_size=batch_size_eval,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers if num_workers > 0 else False,
        )
    if val_set is not None:
        loaders["val"] = DataLoader(
            val_set,
            batch_size=batch_size_eval,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers if num_workers > 0 else False,
        )

    return loaders, (train_set, val_set, test_set)
