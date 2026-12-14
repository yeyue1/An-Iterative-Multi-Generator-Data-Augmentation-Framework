from __future__ import annotations

"""Run-matched descriptive statistics, bootstrap CIs, and variance decomposition.

Supports paired differences with percentile bootstrap confidence intervals and
explicit decomposition of sampling/partition variability versus model
initialization variability across repeated group-disjoint / nested CV splits.
"""

import numpy as np


def paired_differences(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must have the same shape, got {a.shape} and {b.shape}")
    return a - b


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lower = float(np.quantile(samples, alpha / 2.0))
    upper = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return lower, upper


def summarize_paired(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Summarise a - b over matched runs or partitions."""
    diffs = paired_differences(a, b)
    low, high = bootstrap_ci(diffs, seed=seed)
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_difference": float(np.mean(diffs)),
        "std_difference": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
        "ci_low": low,
        "ci_high": high,
        "n_runs": int(len(diffs)),
    }


def decompose_variability(scores_matrix: np.ndarray) -> dict[str, float]:
    """Decompose total variance into partition (sampling) vs initialization components.

    Parameters
    ----------
    scores_matrix:
        2D array of shape ``[n_partitions, n_seeds]`` where rows correspond to
        distinct group-disjoint splits/folds and columns correspond to random
        model initializations on each split.

    Returns
    -------
    Dictionary with overall mean, total SD, random-effects ANOVA estimates of
    between-partition SD (sampling variability) and within-partition SD
    (initialization variability), plus variance shares (%).
    """
    mat = np.asarray(scores_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D array [n_partitions, n_seeds], got shape {mat.shape}")
    n_parts, n_seeds = mat.shape
    grand_mean = float(np.mean(mat))
    total_sd = float(np.std(mat.ravel(), ddof=1)) if mat.size > 1 else 0.0

    # Within-partition (initialization) mean square error.
    if n_seeds > 1:
        within_vars = np.var(mat, axis=1, ddof=1)
        ms_within = float(np.mean(within_vars))
    else:
        ms_within = 0.0

    # Between-partition mean square.
    part_means = np.mean(mat, axis=1)
    if n_parts > 1:
        ms_between = float(n_seeds * np.var(part_means, ddof=1))
        var_partition = max(0.0, (ms_between - ms_within) / n_seeds)
    else:
        var_partition = 0.0

    var_init = max(0.0, ms_within)
    var_sum = var_partition + var_init
    return {
        "n_partitions": int(n_parts),
        "n_seeds": int(n_seeds),
        "mean": grand_mean,
        "total_sd": total_sd,
        "partition_sd": float(np.sqrt(var_partition)),
        "initialization_sd": float(np.sqrt(var_init)),
        "partition_var_share_pct": float(100.0 * var_partition / var_sum) if var_sum > 0 else 0.0,
        "initialization_var_share_pct": float(100.0 * var_init / var_sum) if var_sum > 0 else 0.0,
    }


def summarize_nested_paired(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    seed: int = 0,
) -> dict[str, float]:
    """Paired summary and variability decomposition across [n_partitions, n_seeds]."""
    mat_a = np.asarray(scores_a, dtype=np.float64)
    mat_b = np.asarray(scores_b, dtype=np.float64)
    if mat_a.shape != mat_b.shape or mat_a.ndim != 2:
        raise ValueError("scores_a and scores_b must be 2D arrays with identical shapes")
    diff_mat = mat_a - mat_b
    # Partition-level mean differences capture independent sampling units.
    part_diffs = diff_mat.mean(axis=1)
    ci_part_low, ci_part_high = bootstrap_ci(part_diffs, seed=seed)
    ci_all_low, ci_all_high = bootstrap_ci(diff_mat.ravel(), seed=seed + 1)
    decomp = decompose_variability(diff_mat)
    return {
        "mean_a": float(mat_a.mean()),
        "mean_b": float(mat_b.mean()),
        "mean_difference": float(diff_mat.mean()),
        "partition_ci_low": ci_part_low,
        "partition_ci_high": ci_part_high,
        "overall_ci_low": ci_all_low,
        "overall_ci_high": ci_all_high,
        "diff_partition_sd": decomp["partition_sd"],
        "diff_initialization_sd": decomp["initialization_sd"],
        "n_partitions": int(mat_a.shape[0]),
        "n_seeds": int(mat_a.shape[1]),
    }
