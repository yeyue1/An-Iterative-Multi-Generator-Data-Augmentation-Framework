from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import DataConfig


@dataclass
class DatasetSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    label_to_index: dict[str, int]
    index_to_label: dict[int, str]
    train_metadata: dict[str, np.ndarray] = field(default_factory=dict)
    val_metadata: dict[str, np.ndarray] = field(default_factory=dict)
    test_metadata: dict[str, np.ndarray] = field(default_factory=dict)


def _subset_metadata(
    metadata: dict[str, np.ndarray], indices: np.ndarray
) -> dict[str, np.ndarray]:
    return {name: np.asarray(values)[indices] for name, values in metadata.items()}


def load_fault_dataset(
    config: DataConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, np.ndarray]]:
    """Load a PV fault dataset from CSV or NPZ.

    CSV format:
        label,f0,f1,...,f99

    NPZ format:
        arrays named x and y. y may contain string labels or integer labels.
    """
    if config.data_path is None:
        raise FileNotFoundError(
            "No data path was provided. Pass --data-path to a CSV/NPZ file after "
            "the real I-V dataset is available."
        )

    path = Path(config.data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    metadata: dict[str, np.ndarray] = {}

    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=True)
        x = np.asarray(data["x"], dtype=np.float32)
        y_raw = np.asarray(data["y"])
        for name in config.metadata_columns:
            if name in data.files:
                metadata[name] = np.asarray(data[name])
    elif path.suffix.lower() == ".csv":
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "CSV loading requires pandas. Install dependencies with "
                "`pip install -r requirements.txt`, or provide an NPZ file."
            ) from exc

        frame = pd.read_csv(path)
        if config.label_column not in frame.columns:
            raise ValueError(f"Missing label column: {config.label_column}")
        y_raw = frame[config.label_column].to_numpy()
        metadata_cols = [c for c in config.metadata_columns if c in frame.columns]
        for name in metadata_cols:
            metadata[name] = frame[name].to_numpy()
        if config.feature_prefix:
            feature_cols = [c for c in frame.columns if c.startswith(config.feature_prefix)]
        else:
            excluded = {config.label_column, *metadata_cols}
            feature_cols = [c for c in frame.columns if c not in excluded]
        x = frame[feature_cols].to_numpy(dtype=np.float32)
    else:
        raise ValueError("Supported dataset formats are .csv and .npz")

    if x.ndim != 2:
        raise ValueError(f"Expected x to be 2D [samples, features], got shape {x.shape}")
    if x.shape[1] != config.feature_dim:
        raise ValueError(
            f"Expected {config.feature_dim} I-V points per sample, got {x.shape[1]}"
        )

    label_to_index = {name: idx for idx, name in enumerate(config.class_names)}
    if np.issubdtype(y_raw.dtype, np.integer):
        y = y_raw.astype(np.int64)
    else:
        missing = sorted(set(map(str, y_raw)) - set(label_to_index))
        if missing:
            raise ValueError(f"Unknown labels in dataset: {missing}")
        y = np.asarray([label_to_index[str(label)] for label in y_raw], dtype=np.int64)

    return x, y, label_to_index, metadata


def construct_scenario(
    x: np.ndarray,
    y: np.ndarray,
    scenario: str,
    config: DataConfig,
    seed: int,
    metadata: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    metadata = metadata or {}
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    labels = np.unique(y)

    if scenario == "imbalanced":
        indices = np.arange(len(y))
        return x.copy(), y.copy(), _subset_metadata(metadata, indices)

    min_count = min(int(np.sum(y == label)) for label in labels)
    for label in labels:
        class_indices = np.where(y == label)[0]
        if scenario == "balanced":
            n_select = min_count
        elif scenario == "scarce":
            n_select = max(1, int(round(len(class_indices) * config.scarce_ratio)))
        else:
            raise ValueError("scenario must be balanced, imbalanced, or scarce")
        selected.extend(rng.choice(class_indices, size=n_select, replace=False).tolist())

    selected_array = np.asarray(selected, dtype=np.int64)
    rng.shuffle(selected_array)
    return (
        x[selected_array].copy(),
        y[selected_array].copy(),
        _subset_metadata(metadata, selected_array),
    )


def _build_normalized_split(
    x: np.ndarray,
    y: np.ndarray,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    label_to_index: dict[str, int],
    metadata: dict[str, np.ndarray] | None = None,
) -> DatasetSplit:
    metadata = metadata or {}
    x_train, y_train = x[idx_train], y[idx_train]
    x_val, y_val = x[idx_val], y[idx_val]
    x_test, y_test = x[idx_test], y[idx_test]

    train_min = x_train.min(axis=0, keepdims=True)
    train_range = x_train.max(axis=0, keepdims=True) - train_min
    train_range = np.where(train_range > 1e-12, train_range, 1.0)
    x_train = np.clip((x_train - train_min) / train_range, 0.0, 1.0)
    x_val = np.clip((x_val - train_min) / train_range, 0.0, 1.0)
    x_test = np.clip((x_test - train_min) / train_range, 0.0, 1.0)
    index_to_label = {idx: label for label, idx in label_to_index.items()}
    return DatasetSplit(
        x_train=x_train.astype(np.float32),
        y_train=y_train.astype(np.int64),
        x_val=x_val.astype(np.float32),
        y_val=y_val.astype(np.int64),
        x_test=x_test.astype(np.float32),
        y_test=y_test.astype(np.int64),
        label_to_index=label_to_index,
        index_to_label=index_to_label,
        train_metadata=_subset_metadata(metadata, idx_train),
        val_metadata=_subset_metadata(metadata, idx_val),
        test_metadata=_subset_metadata(metadata, idx_test),
    )


def summarize_metadata_groups(
    y: np.ndarray,
    metadata: dict[str, np.ndarray],
    class_names: list[str],
) -> dict[str, dict[str, object]]:
    """Report group definitions, sample counts, and per-class coverage."""
    summary: dict[str, dict[str, object]] = {}
    for col, values in metadata.items():
        arr = np.asarray(values)
        unique_vals, counts = np.unique(arr.astype(str), return_counts=True)
        group_details: dict[str, dict[str, int]] = {}
        for g_val in unique_vals:
            mask = arr.astype(str) == g_val
            per_class = {
                class_names[cid]: int(np.sum(y[mask] == cid))
                for cid in range(len(class_names))
            }
            group_details[str(g_val)] = {"total": int(np.sum(mask)), **per_class}
        summary[col] = {
            "n_groups": int(len(unique_vals)),
            "min_group_size": int(counts.min()) if len(counts) else 0,
            "max_group_size": int(counts.max()) if len(counts) else 0,
            "median_group_size": float(np.median(counts)) if len(counts) else 0.0,
            "groups": group_details,
        }
    return summary


def make_split(
    x: np.ndarray,
    y: np.ndarray,
    label_to_index: dict[str, int],
    config: DataConfig,
    seed: int,
    metadata: dict[str, np.ndarray] | None = None,
) -> DatasetSplit:
    metadata = metadata or {}
    try:
        from sklearn.model_selection import train_test_split
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Dataset splitting requires scikit-learn. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    indices = np.arange(len(y))
    idx_train, idx_tmp = train_test_split(
        indices,
        train_size=config.train_ratio,
        random_state=seed,
        stratify=y,
    )
    relative_val = config.val_ratio / (config.val_ratio + config.test_ratio)
    idx_val, idx_test = train_test_split(
        idx_tmp,
        train_size=relative_val,
        random_state=seed + 1,
        stratify=y[idx_tmp],
    )
    return _build_normalized_split(
        x, y, idx_train, idx_val, idx_test, label_to_index, metadata
    )


def _assign_groups_stratified(
    y: np.ndarray,
    groups: np.ndarray,
    ratios: tuple[float, float, float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition unique groups into disjoint (train, val, test) preserving class balance."""
    rng = np.random.default_rng(seed)
    group_str = np.asarray(groups).astype(str)
    unique_groups = np.unique(group_str)
    if len(unique_groups) < 3:
        raise ValueError(
            f"Group-disjoint 3-way split requires at least 3 distinct groups; got {len(unique_groups)}"
        )

    n_classes = int(np.max(y)) + 1
    total_per_class = np.bincount(y, minlength=n_classes).astype(np.float64)
    target_counts = [total_per_class * r for r in ratios]

    # Sort groups by descending size with random tie-breaking so largest groups
    # are placed first while different seeds produce distinct valid partitions.
    perm = rng.permutation(len(unique_groups))
    shuffled_groups = unique_groups[perm]
    group_indices = {g: np.where(group_str == g)[0] for g in shuffled_groups}
    ordered_groups = sorted(
        shuffled_groups, key=lambda g: len(group_indices[g]), reverse=True
    )

    buckets: list[list[int]] = [[], [], []]
    bucket_class_counts = [np.zeros(n_classes, dtype=np.float64) for _ in range(3)]

    for g in ordered_groups:
        g_idx = group_indices[g]
        g_counts = np.bincount(y[g_idx], minlength=n_classes).astype(np.float64)

        # Ensure every bucket receives at least one group before purely optimizing deficit.
        empty_buckets = [b for b in range(3) if len(buckets[b]) == 0]
        if empty_buckets and len(ordered_groups) - sum(len(b) > 0 for b in buckets) <= len(empty_buckets):
            candidates = empty_buckets
        else:
            candidates = [0, 1, 2]

        best_bucket = candidates[0]
        best_cost = float("inf")
        for b in candidates:
            projected = bucket_class_counts[b] + g_counts
            norm_err = np.sum(
                ((projected - target_counts[b]) / np.maximum(target_counts[b], 1.0)) ** 2
            )
            if norm_err < best_cost:
                best_cost = norm_err
                best_bucket = b

        buckets[best_bucket].extend(g_idx.tolist())
        bucket_class_counts[best_bucket] += g_counts

    return (
        np.asarray(buckets[0], dtype=np.int64),
        np.asarray(buckets[1], dtype=np.int64),
        np.asarray(buckets[2], dtype=np.int64),
    )


def make_group_disjoint_split(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    label_to_index: dict[str, int],
    config: DataConfig,
    seed: int,
    metadata: dict[str, np.ndarray] | None = None,
) -> DatasetSplit:
    """Create a strictly group-disjoint train/validation/test split."""
    idx_train, idx_val, idx_test = _assign_groups_stratified(
        y,
        groups,
        (config.train_ratio, config.val_ratio, config.test_ratio),
        seed=seed,
    )
    return _build_normalized_split(
        x, y, idx_train, idx_val, idx_test, label_to_index, metadata
    )


def make_chronological_split(
    x: np.ndarray,
    y: np.ndarray,
    dates: np.ndarray,
    label_to_index: dict[str, int],
    config: DataConfig,
    metadata: dict[str, np.ndarray] | None = None,
) -> DatasetSplit:
    """Split strictly forward in time (train < val < test), keeping identical dates together."""
    date_arr = np.asarray(dates).astype(str)
    unique_dates = np.sort(np.unique(date_arr))
    if len(unique_dates) < 3:
        raise ValueError(
            f"Chronological 3-way split requires at least 3 distinct dates/timestamps; got {len(unique_dates)}"
        )

    ordered_groups = [np.where(date_arr == d)[0] for d in unique_dates]
    n_total = len(y)
    train_cut = int(round(n_total * config.train_ratio))
    val_cut = int(round(n_total * (config.train_ratio + config.val_ratio)))

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    running = 0
    for i, grp in enumerate(ordered_groups):
        remaining = len(ordered_groups) - i
        if not val_idx and remaining == 2:
            val_idx.extend(grp.tolist())
        elif not test_idx and remaining == 1:
            test_idx.extend(grp.tolist())
        elif running < train_cut and (len(train_idx) == 0 or running + len(grp) <= val_cut):
            train_idx.extend(grp.tolist())
        elif running < val_cut:
            val_idx.extend(grp.tolist())
        else:
            test_idx.extend(grp.tolist())
        running += len(grp)

    if not train_idx or not val_idx or not test_idx:
        raise ValueError("Chronological split produced an empty subset")

    return _build_normalized_split(
        x,
        y,
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
        label_to_index,
        metadata,
    )


def make_nested_group_splits(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    label_to_index: dict[str, int],
    config: DataConfig,
    n_outer_folds: int = 5,
    seed: int = 42,
    metadata: dict[str, np.ndarray] | None = None,
) -> list[DatasetSplit]:
    """Generate outer group-disjoint folds, each with a group-disjoint inner train/val split.

    This supports nested cross-validation where every augmentation policy,
    generator, MOPSO weight, and screening gate is fit solely inside the outer
    training+validation groups and evaluated on completely unseen outer test groups.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    group_arr = np.asarray(groups).astype(str)
    unique_groups = np.unique(group_arr)
    effective_folds = min(n_outer_folds, len(unique_groups))
    if effective_folds < 2:
        raise ValueError("Nested group CV requires at least 2 distinct groups")

    splitter = StratifiedGroupKFold(
        n_splits=effective_folds, shuffle=True, random_state=seed
    )
    splits: list[DatasetSplit] = []
    val_fraction_within_trainval = config.val_ratio / (
        config.train_ratio + config.val_ratio
    )

    for fold_idx, (trainval_idx, test_idx) in enumerate(
        splitter.split(x, y, group_arr)
    ):
        tv_groups = group_arr[trainval_idx]
        unique_tv = np.unique(tv_groups)
        if len(unique_tv) >= 2:
            inner_folds = min(
                max(2, int(round(1.0 / max(val_fraction_within_trainval, 0.1)))),
                len(unique_tv),
            )
            inner = StratifiedGroupKFold(
                n_splits=inner_folds, shuffle=True, random_state=seed + fold_idx + 1
            )
            inner_train_rel, inner_val_rel = next(
                inner.split(x[trainval_idx], y[trainval_idx], tv_groups)
            )
            idx_train = trainval_idx[inner_train_rel]
            idx_val = trainval_idx[inner_val_rel]
        else:
            from sklearn.model_selection import train_test_split

            idx_train, idx_val = train_test_split(
                trainval_idx,
                test_size=val_fraction_within_trainval,
                random_state=seed + fold_idx + 1,
                stratify=y[trainval_idx],
            )
        splits.append(
            _build_normalized_split(
                x, y, idx_train, idx_val, test_idx, label_to_index, metadata
            )
        )
    return splits


def load_scenario_split(
    data_config: DataConfig,
    scenario: str,
    seed: int,
) -> DatasetSplit:
    x, y, label_to_index, metadata = load_fault_dataset(data_config)
    x_scenario, y_scenario, metadata_scenario = construct_scenario(
        x, y, scenario, data_config, seed, metadata
    )
    if data_config.split_mode == "group_disjoint":
        col = data_config.group_column or data_config.module_column
        if col not in metadata_scenario:
            raise ValueError(
                f"group_disjoint split requires metadata column '{col}', "
                f"available: {sorted(metadata_scenario)}"
            )
        return make_group_disjoint_split(
            x_scenario,
            y_scenario,
            metadata_scenario[col],
            label_to_index,
            data_config,
            seed,
            metadata_scenario,
        )
    if data_config.split_mode == "chronological":
        col = data_config.date_column
        if col not in metadata_scenario:
            raise ValueError(
                f"chronological split requires metadata column '{col}', "
                f"available: {sorted(metadata_scenario)}"
            )
        return make_chronological_split(
            x_scenario,
            y_scenario,
            metadata_scenario[col],
            label_to_index,
            data_config,
            metadata_scenario,
        )
    return make_split(
        x_scenario, y_scenario, label_to_index, data_config, seed, metadata_scenario
    )
