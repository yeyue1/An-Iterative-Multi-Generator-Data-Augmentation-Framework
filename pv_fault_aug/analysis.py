from __future__ import annotations

"""Error, robustness, and physical-consistency analyses.

These helpers implement the additional evaluations reported after the main
comparison: class confusion, operating-regime performance, measurement and
domain perturbations, group-held-out shifts, and physical I-V parameters.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .config import DataConfig, ExperimentConfig
from .data import DatasetSplit
from .metrics import classification_metrics


# --------------------------------------------------------------------------- #
# Confusion and class-pair analysis
# --------------------------------------------------------------------------- #
def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.zeros((n_classes, n_classes), dtype=np.float64)
    for t, p in zip(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)):
        counts[t, p] += 1
    return counts


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Row-normalised confusion matrix in percent."""
    counts = confusion_counts(y_true, y_pred, n_classes)
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return counts / row_sums * 100.0


def normalize_confusion_counts(counts: np.ndarray) -> np.ndarray:
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return counts / row_sums * 100.0


def class_pair_table_from_counts(
    counts: np.ndarray,
    class_names: list[str],
    top_k: int = 10,
) -> list[dict[str, float | int | str]]:
    """Off-diagonal confusions from pooled confusion counts.

    Each row reports the pooled count of true-class records predicted as the
    competing class, the pooled support of the true class, and the percentage
    of that support, mirroring Table 9 of the manuscript.
    """
    counts = np.asarray(counts, dtype=np.float64)
    support = counts.sum(axis=1)
    pairs = []
    for true_id in range(counts.shape[0]):
        for pred_id in range(counts.shape[1]):
            if true_id == pred_id or counts[true_id, pred_id] <= 0:
                continue
            pairs.append(
                {
                    "true": class_names[true_id],
                    "predicted": class_names[pred_id],
                    "count": int(counts[true_id, pred_id]),
                    "support": int(support[true_id]),
                    "rate": float(
                        counts[true_id, pred_id] / max(support[true_id], 1) * 100.0
                    ),
                }
            )
    pairs.sort(key=lambda item: item["rate"], reverse=True)
    return pairs[:top_k]


def class_pair_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    index_to_label: dict[int, str],
    top_k: int = 10,
) -> list[dict[str, float | int | str]]:
    """Convenience wrapper around :func:`class_pair_table_from_counts`."""
    counts = confusion_counts(y_true, y_pred, len(index_to_label))
    names = [index_to_label[idx] for idx in range(len(index_to_label))]
    return class_pair_table_from_counts(counts, names, top_k)


# --------------------------------------------------------------------------- #
# Operating-regime analysis
# --------------------------------------------------------------------------- #
def regime_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    values: np.ndarray,
    bins: list[tuple[float, float]],
    n_classes: int,
) -> list[dict[str, float | int | str]]:
    """F1-macro and sample count inside each metadata bin (no retraining)."""
    values = np.asarray(values, dtype=np.float64)
    rows = []
    for low, high in bins:
        mask = (values >= low) & (values < high)
        if not np.any(mask):
            continue
        metrics = classification_metrics(y_true[mask], y_pred[mask], None, n_classes)
        rows.append(
            {
                "low": float(low),
                "high": float(high),
                "samples": int(mask.sum()),
                "f1_macro": metrics["f1_macro"],
            }
        )
    return rows


IRRADIANCE_BINS = [(600.0, 700.0), (700.0, 800.0), (800.0, 900.0), (900.0, 1000.0)]
TEMPERATURE_BINS = [(15.0, 25.0), (25.0, 35.0), (35.0, 45.0)]


# --------------------------------------------------------------------------- #
# Measurement and domain perturbations
# --------------------------------------------------------------------------- #
def apply_perturbation(
    x: np.ndarray,
    kind: str,
    level: float,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float32)
    if kind == "none":
        return x.copy()
    if kind == "gaussian":
        power = float(np.mean(x**2))
        snr = max(level, 1e-6)
        sigma = np.sqrt(power / (10.0 ** (snr / 10.0)))
        return np.clip(x + rng.normal(0.0, sigma, x.shape).astype(np.float32), 0.0, 1.0)
    if kind == "missing":
        out = x.copy()
        n_points = x.shape[1]
        n_missing = max(1, int(round(level * n_points)))
        for row in range(out.shape[0]):
            idx = np.sort(rng.choice(n_points, size=n_missing, replace=False))
            valid = np.setdiff1d(np.arange(n_points), idx)
            if len(valid) >= 2:
                out[row, idx] = np.interp(idx, valid, out[row, valid])
        return out
    if kind == "gain":
        return np.clip(x * (1.0 + level), 0.0, 1.0)
    if kind == "offset":
        return np.clip(x + level, 0.0, 1.0)
    raise ValueError(f"Unknown perturbation: {kind}")


PERTURBATION_SETTINGS = (
    [("none", 0.0)]
    + [("gaussian", snr) for snr in (30.0, 20.0, 10.0)]
    + [("missing", frac) for frac in (0.05, 0.10, 0.20)]
    + [("gain", level) for level in (0.02, 0.05)]
    + [("offset", level) for level in (0.01, 0.03)]
)


def evaluate_perturbations(
    predict_fn,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    settings=PERTURBATION_SETTINGS,
    seed: int = 0,
) -> list[dict[str, float | str]]:
    rows = []
    for kind, level in settings:
        x_perturbed = apply_perturbation(x_test, kind, level, seed=seed)
        prob = predict_fn(x_perturbed)
        pred = prob.argmax(axis=1)
        metrics = classification_metrics(y_test, pred, prob, n_classes)
        rows.append(
            {
                "kind": kind,
                "level": float(level),
                "f1_macro": metrics["f1_macro"],
                "accuracy": metrics["accuracy"],
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Group-held-out evaluation (unseen modules / operating conditions)
# --------------------------------------------------------------------------- #
def make_group_heldout_split(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    config: DataConfig,
    seed: int,
    test_fraction: float = 0.25,
) -> DatasetSplit:
    """Hold out whole groups for testing, then split the rest into train/val."""
    from sklearn.model_selection import train_test_split

    from .data import DatasetSplit, _subset_metadata

    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("At least two groups are required for a group-held-out split")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_groups)
    n_test = max(1, int(round(len(unique_groups) * test_fraction)))
    test_groups = set(shuffled[:n_test].tolist())
    test_mask = np.array([g in test_groups for g in groups])
    trainval_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]

    rel_val = config.val_ratio / (config.val_ratio + config.test_ratio)
    train_idx, val_idx = train_test_split(
        trainval_idx,
        train_size=1.0 - rel_val,
        random_state=seed,
        stratify=y[trainval_idx],
    )

    x_train_raw = x[train_idx]
    x_min = x_train_raw.min(axis=0, keepdims=True)
    x_range = x_train_raw.max(axis=0, keepdims=True) - x_min
    x_range = np.where(x_range > 1e-12, x_range, 1.0)

    def scale(arr: np.ndarray) -> np.ndarray:
        return np.clip((arr - x_min) / x_range, 0.0, 1.0).astype(np.float32)

    label_to_index = {name: idx for idx, name in enumerate(config.class_names)}
    index_to_label = {idx: name for name, idx in label_to_index.items()}
    return DatasetSplit(
        x_train=scale(x[train_idx]),
        y_train=y[train_idx].astype(np.int64),
        x_val=scale(x[val_idx]),
        y_val=y[val_idx].astype(np.int64),
        x_test=scale(x[test_idx]),
        y_test=y[test_idx].astype(np.int64),
        label_to_index=label_to_index,
        index_to_label=index_to_label,
    )


# --------------------------------------------------------------------------- #
# Physical I-V parameters
# --------------------------------------------------------------------------- #
def physical_parameters(
    curves: np.ndarray,
    voltage_max: float | None = None,
    current_max: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute Voc, Isc, Pmax, and fill factor for normalised I-V curves.

    ``curves`` are expected on a normalised [0, 1] grid with current samples
    ordered from short circuit (index 0) to open circuit (last index).  When
    ``voltage_max`` / ``current_max`` are given, the values are mapped back to
    physical units.
    """
    curves = np.asarray(curves, dtype=np.float64)
    n_points = curves.shape[1]
    voltage = np.linspace(0.0, 1.0, n_points)
    current = curves
    i_sc = current[:, 0].copy()
    v_oc = np.zeros(len(curves), dtype=np.float64)
    for row in range(len(curves)):
        below = np.where(current[row] <= 0.01 * max(i_sc[row], 1e-9))[0]
        if len(below) == 0:
            v_oc[row] = 1.0
        else:
            idx = int(below[0])
            if idx == 0:
                v_oc[row] = 0.0
            else:
                v0, v1 = voltage[idx - 1], voltage[idx]
                i0, i1 = current[row, idx - 1], current[row, idx]
                frac = 0.0 if i0 == i1 else (i0 - 0.0) / (i0 - i1)
                v_oc[row] = v0 + frac * (v1 - v0)
    power = current * voltage[None, :]
    p_max = power.max(axis=1)
    denominator = np.maximum(v_oc * i_sc, 1e-6)
    fill_factor = np.clip(p_max / denominator, 0.0, 1.0)
    if voltage_max is not None and current_max is not None:
        v_oc = v_oc * voltage_max
        i_sc = i_sc * current_max
        p_max = p_max * voltage_max * current_max
    return {
        "voc": v_oc,
        "isc": i_sc,
        "pmax": p_max,
        "fill_factor": fill_factor,
    }


def summarize_physical(
    real_curves: np.ndarray,
    generated_curves: np.ndarray,
    voltage_max: float | None = None,
    current_max: float | None = None,
) -> dict[str, dict[str, float]]:
    real = physical_parameters(real_curves, voltage_max, current_max)
    generated = physical_parameters(generated_curves, voltage_max, current_max)
    summary: dict[str, dict[str, float]] = {}
    for key in real:
        real_mean = float(np.nanmean(real[key]))
        gen_mean = float(np.nanmean(generated[key]))
        if not np.isfinite(real_mean) or np.isfinite(real_mean) and abs(real_mean) < 1e-9:
            rel_error = float("nan")
        else:
            rel_error = abs(gen_mean - real_mean) / abs(real_mean) * 100.0
        summary[key] = {
            "real_mean": real_mean,
            "generated_mean": gen_mean,
            "relative_error_pct": rel_error,
        }
    return summary


def predict_with_model(config: ExperimentConfig, model, x: np.ndarray, device: torch.device) -> np.ndarray:
    from .models.classifier import predict_proba

    return predict_proba(model, x, device)


# --------------------------------------------------------------------------- #
# Expanded physical realism, distributional metrics, memorization & failures
# (Reviewer 1 Round-2 Comment 6)
# --------------------------------------------------------------------------- #
def energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Multivariate energy distance between empirical samples x and y."""
    from sklearn.metrics import pairwise_distances

    if len(x) == 0 or len(y) == 0:
        return float("nan")
    d_xy = pairwise_distances(x, y, metric="euclidean").mean()
    d_xx = pairwise_distances(x, x, metric="euclidean").mean()
    d_yy = pairwise_distances(y, y, metric="euclidean").mean()
    return float(max(0.0, 2.0 * d_xy - d_xx - d_yy))


def mean_ks_statistic(x: np.ndarray, y: np.ndarray) -> float:
    """Mean two-sample 1D Kolmogorov-Smirnov statistic across curve points."""
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ks_vals: list[float] = []
    for col in range(x.shape[1]):
        xv = np.sort(x[:, col])
        yv = np.sort(y[:, col])
        grid = np.concatenate([xv, yv])
        cdf_x = np.searchsorted(xv, grid, side="right") / len(xv)
        cdf_y = np.searchsorted(yv, grid, side="right") / len(yv)
        ks_vals.append(float(np.max(np.abs(cdf_x - cdf_y))))
    return float(np.mean(ks_vals))


def coverage_and_density(
    real: np.ndarray,
    generated: np.ndarray,
    k: int = 5,
) -> dict[str, float]:
    """Improved density and coverage metrics (Naeem et al., 2020)."""
    from sklearn.metrics import pairwise_distances

    if len(real) < 2 or len(generated) == 0:
        return {"coverage": float("nan"), "density": float("nan")}
    k_eff = min(k, len(real) - 1)
    d_rr = pairwise_distances(real, real, metric="euclidean")
    np.fill_diagonal(d_rr, np.inf)
    radii = np.partition(d_rr, k_eff - 1, axis=1)[:, k_eff - 1]
    d_rg = pairwise_distances(real, generated, metric="euclidean")
    within = d_rg <= radii[:, None]
    coverage = float(np.mean(np.any(within, axis=1)))
    density = float(np.mean(np.sum(within, axis=0) / k_eff))
    return {"coverage": coverage, "density": density}


def curve_shape_characteristics(
    curves: np.ndarray,
    voltage_max: float | None = None,
    current_max: float | None = None,
    mono_tol: float = 0.005,
) -> dict[str, float]:
    """Compute physical I-V curve characteristics for any fault class.

    Includes standard operating parameters (Voc, Isc, Pmp, FF), identity
    consistency |Voc*Isc*FF - Pmp|/Pmp, monotonicity violation rate
    (dI/dV > mono_tol), shunt-region slope near short circuit, series-region
    slope near open circuit, and local knee/step inflection count (relevant for
    partial shading).
    """
    curves = np.asarray(curves, dtype=np.float64)
    if len(curves) == 0:
        return {}
    params = physical_parameters(curves, voltage_max, current_max)
    diffs = np.diff(curves, axis=1)
    mono_violation_rate = float(np.mean(diffs > mono_tol))
    max_positive_jump = float(np.mean(np.max(np.maximum(diffs, 0.0), axis=1)))

    # Shunt slope (first 15% of voltage grid) and series slope (last 15% before Voc).
    n_pts = curves.shape[1]
    dv = (voltage_max or 1.0) / max(n_pts - 1, 1)
    shunt_end = max(2, int(round(0.15 * n_pts)))
    shunt_slope = float(
        np.mean((curves[:, shunt_end - 1] - curves[:, 0]) / ((shunt_end - 1) * dv))
    )
    series_start = min(n_pts - 2, int(round(0.80 * n_pts)))
    series_slope = float(
        np.mean((curves[:, -1] - curves[:, series_start]) / ((n_pts - 1 - series_start) * dv))
    )

    # Number of prominent negative-slope local peaks (inflections/steps, e.g. PS).
    neg_slope = -diffs
    step_counts = []
    for row in neg_slope:
        thresh = max(0.03, float(np.mean(row) + 1.5 * np.std(row)))
        peaks = 0
        for idx in range(1, len(row) - 1):
            if row[idx] > thresh and row[idx] >= row[idx - 1] and row[idx] >= row[idx + 1]:
                peaks += 1
        step_counts.append(peaks)

    pmax = np.maximum(params["pmax"], 1e-9)
    identity_err = np.abs(
        params["voc"] * params["isc"] * params["fill_factor"] - params["pmax"]
    ) / pmax

    return {
        "voc_mean": float(np.nanmean(params["voc"])),
        "voc_std": float(np.nanstd(params["voc"], ddof=1)) if len(curves) > 1 else 0.0,
        "isc_mean": float(np.nanmean(params["isc"])),
        "isc_std": float(np.nanstd(params["isc"], ddof=1)) if len(curves) > 1 else 0.0,
        "pmax_mean": float(np.nanmean(params["pmax"])),
        "pmax_std": float(np.nanstd(params["pmax"], ddof=1)) if len(curves) > 1 else 0.0,
        "ff_mean": float(np.nanmean(params["fill_factor"])),
        "ff_std": float(np.nanstd(params["fill_factor"], ddof=1)) if len(curves) > 1 else 0.0,
        "identity_rel_err_pct": float(np.mean(identity_err) * 100.0),
        "mono_violation_rate_pct": mono_violation_rate * 100.0,
        "max_positive_jump": max_positive_jump,
        "shunt_slope": shunt_slope,
        "series_slope": series_slope,
        "inflection_count_mean": float(np.mean(step_counts)),
    }


def single_diode_physics_residual(curves: np.ndarray) -> np.ndarray:
    """Per-curve RMSE residual against a smooth physical single-diode envelope.

    Fits I_hat(v) = clip(I_sc - a * (exp(b * v) - 1) - g_sh * v, 0, I_sc) over
    a coarse grid of exponent rates b with closed-form nonnegative least squares
    for (a, g_sh), providing a deterministic physics-consistency check for both
    real and generated curves without requiring external optimizers.
    """
    curves = np.asarray(curves, dtype=np.float64)
    n_pts = curves.shape[1]
    v = np.linspace(0.0, 1.0, n_pts)
    b_grid = np.linspace(3.0, 18.0, 16)
    basis_list = []
    for b in b_grid:
        exp_term = (np.exp(b * v) - 1.0) / (np.exp(b) - 1.0)
        basis_list.append(np.column_stack([exp_term, v]))

    residuals = np.zeros(len(curves), dtype=np.float64)
    for idx, curve in enumerate(curves):
        i_sc = max(float(curve[0]), 1e-6)
        target = np.maximum(i_sc - curve, 0.0)
        best_rmse = float("inf")
        for design in basis_list:
            coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
            coeffs = np.maximum(coeffs, 0.0)
            pred = np.clip(i_sc - design @ coeffs, 0.0, max(i_sc, 1.0))
            rmse = float(np.sqrt(np.mean((curve - pred) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
        residuals[idx] = best_rmse
    return residuals


def memorization_test(
    x_train: np.ndarray,
    x_test: np.ndarray,
    x_generated: np.ndarray,
) -> dict[str, float]:
    """Nearest-neighbor memorization check (Distance to Closest Record, DCR).

    Compares the nearest-neighbor Euclidean distance from generated samples to
    D_train against the reference distance from unseen real test samples to
    D_train. A ratio d_gen_train / d_test_train close to or above 1 indicates
    generalization rather than verbatim memorization of training curves.
    """
    from sklearn.metrics import pairwise_distances

    if len(x_train) == 0 or len(x_test) == 0 or len(x_generated) == 0:
        return {
            "dcr_gen_median": float("nan"),
            "dcr_gen_p05": float("nan"),
            "dcr_test_median": float("nan"),
            "dcr_test_p05": float("nan"),
            "nn_distance_ratio": float("nan"),
            "near_duplicate_rate_pct": float("nan"),
        }
    d_gen_train = pairwise_distances(x_generated, x_train, metric="euclidean").min(axis=1)
    d_test_train = pairwise_distances(x_test, x_train, metric="euclidean").min(axis=1)
    ref_p05 = float(np.quantile(d_test_train, 0.05))
    gen_med = float(np.median(d_gen_train))
    test_med = float(np.median(d_test_train))
    return {
        "dcr_gen_median": gen_med,
        "dcr_gen_p05": float(np.quantile(d_gen_train, 0.05)),
        "dcr_test_median": test_med,
        "dcr_test_p05": ref_p05,
        "nn_distance_ratio": float(gen_med / max(test_med, 1e-12)),
        "near_duplicate_rate_pct": float(np.mean(d_gen_train < ref_p05) * 100.0),
    }


def evaluate_physical_realism_comprehensive(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    x_gen: np.ndarray,
    y_gen: np.ndarray,
    source_gen: np.ndarray | None,
    class_names: list[str],
    voltage_max: float | None = None,
    current_max: float | None = None,
) -> dict[str, object]:
    """Full physical-realism audit across all classes and all generators."""
    from .screening import feature_wasserstein, rbf_mmd

    per_class: list[dict[str, object]] = []
    for class_id, name in enumerate(class_names):
        r_tr = x_train[y_train == class_id]
        r_te = x_test[y_test == class_id]
        g_c = x_gen[y_gen == class_id]
        if len(r_tr) == 0 or len(g_c) == 0:
            continue
        real_char = curve_shape_characteristics(r_tr, voltage_max, current_max)
        gen_char = curve_shape_characteristics(g_c, voltage_max, current_max)
        cov_den = coverage_and_density(r_tr, g_c)
        mem = memorization_test(r_tr, r_te if len(r_te) else r_tr, g_c)
        real_res = single_diode_physics_residual(r_tr)
        gen_res = single_diode_physics_residual(g_c)
        per_class.append(
            {
                "class": name,
                "n_real": int(len(r_tr)),
                "n_gen": int(len(g_c)),
                "mmd": rbf_mmd(r_tr, g_c),
                "wd": feature_wasserstein(r_tr, g_c),
                "energy_distance": energy_distance(r_tr, g_c),
                "ks_stat": mean_ks_statistic(r_tr, g_c),
                "coverage": cov_den["coverage"],
                "density": cov_den["density"],
                "real_physics_rmse": float(np.mean(real_res)),
                "gen_physics_rmse": float(np.mean(gen_res)),
                "real_mono_viol_pct": real_char["mono_violation_rate_pct"],
                "gen_mono_viol_pct": gen_char["mono_violation_rate_pct"],
                "real_inflections": real_char["inflection_count_mean"],
                "gen_inflections": gen_char["inflection_count_mean"],
                "voc_rel_err_pct": abs(gen_char["voc_mean"] - real_char["voc_mean"])
                / max(abs(real_char["voc_mean"]), 1e-9)
                * 100.0,
                "isc_rel_err_pct": abs(gen_char["isc_mean"] - real_char["isc_mean"])
                / max(abs(real_char["isc_mean"]), 1e-9)
                * 100.0,
                "pmax_rel_err_pct": abs(gen_char["pmax_mean"] - real_char["pmax_mean"])
                / max(abs(real_char["pmax_mean"]), 1e-9)
                * 100.0,
                "ff_rel_err_pct": abs(gen_char["ff_mean"] - real_char["ff_mean"])
                / max(abs(real_char["ff_mean"]), 1e-9)
                * 100.0,
                **mem,
            }
        )

    per_generator: list[dict[str, object]] = []
    if source_gen is not None and len(source_gen) == len(y_gen):
        for gen_name in sorted(set(map(str, source_gen))):
            g_mask = np.asarray(source_gen).astype(str) == gen_name
            gx, gy = x_gen[g_mask], y_gen[g_mask]
            if len(gy) == 0:
                continue
            mmds, wds, eds = [], [], []
            for cid in range(len(class_names)):
                rm = y_train == cid
                gm = gy == cid
                if np.any(rm) and np.any(gm):
                    mmds.append(rbf_mmd(x_train[rm], gx[gm]))
                    wds.append(feature_wasserstein(x_train[rm], gx[gm]))
                    eds.append(energy_distance(x_train[rm], gx[gm]))
            gen_res = single_diode_physics_residual(gx)
            mem = memorization_test(x_train, x_test, gx)
            char = curve_shape_characteristics(gx, voltage_max, current_max)
            per_generator.append(
                {
                    "generator": gen_name,
                    "n_accepted": int(len(gy)),
                    "mmd_mean": float(np.mean(mmds)) if mmds else float("nan"),
                    "wd_mean": float(np.mean(wds)) if wds else float("nan"),
                    "energy_distance_mean": float(np.mean(eds)) if eds else float("nan"),
                    "physics_rmse_mean": float(np.mean(gen_res)),
                    "mono_viol_pct": char.get("mono_violation_rate_pct", float("nan")),
                    **mem,
                }
            )

    overall_mem = memorization_test(x_train, x_test, x_gen)
    return {
        "per_class": per_class,
        "per_generator": per_generator,
        "overall_memorization": overall_mem,
    }


def extract_failure_examples(
    rejected_g1_x: np.ndarray | None,
    rejected_g1_y: np.ndarray | None,
    rejected_g1_src: np.ndarray | None,
    rejected_g2_x: np.ndarray | None,
    rejected_g2_y: np.ndarray | None,
    rejected_g2_src: np.ndarray | None,
    accepted_x: np.ndarray | None,
    accepted_y: np.ndarray | None,
    accepted_src: np.ndarray | None,
    class_names: list[str],
    top_k: int = 5,
) -> dict[str, list[dict[str, object]]]:
    """Identify worst-case physical failure curves among rejected and accepted samples."""
    out: dict[str, list[dict[str, object]]] = {}
    buckets = [
        ("rejected_gate1", rejected_g1_x, rejected_g1_y, rejected_g1_src),
        ("rejected_gate2", rejected_g2_x, rejected_g2_y, rejected_g2_src),
        ("worst_accepted", accepted_x, accepted_y, accepted_src),
    ]
    for label, bx, by, bsrc in buckets:
        if bx is None or by is None or len(by) == 0:
            out[label] = []
            continue
        res = single_diode_physics_residual(bx)
        mono = np.mean(np.diff(bx, axis=1) > 0.005, axis=1) * 100.0
        order = np.argsort(-(res + 0.01 * mono))[:top_k]
        entries = []
        for idx in order:
            entries.append(
                {
                    "index": int(idx),
                    "class": class_names[int(by[idx])],
                    "generator": str(bsrc[idx]) if bsrc is not None and len(bsrc) > idx else "unknown",
                    "physics_rmse": float(res[idx]),
                    "mono_viol_pct": float(mono[idx]),
                }
            )
        out[label] = entries
    return out
