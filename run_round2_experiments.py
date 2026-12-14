from __future__ import annotations

"""Unified runner for the extended evaluation suite.

Sub-experiments selectable via ``--tasks`` (comma-separated, or ``all``):
  1. ``group_summary``       - Group definitions, sample counts & class coverage (Table 3)
  2. ``leakage_splits``      - Record-stratified vs group-disjoint (module/session/condition)
                               vs chronological split comparison (Table 13)
  3. ``nested_cv``           - Repeated multi-partition group-disjoint nested CV with paired
                               bootstrap 95% CIs and partition vs initialization variance
                               decomposition (Table 14)
  4. ``equal_budget``        - Fair baseline comparison under equal accepted-sample count and
                               matched classifier-evaluation budgets including random-search
                               and validation-selected ensembles (Table 7)
  5. ``physical_realism``    - Full 7-class & per-generator distributional/shape/physics-residual
                               checks, nearest-neighbor memorization test, and failure-example
                               extraction (Table 17, Table S7)
  6. ``weighting_strategies``- MOPSO convergence/archive/round-level weight trace and comparison
                               against softmax, bandit-UCB, greedy, and validation-only
                               (Table 11, Table S3)

Writes per-task CSV/JSON outputs plus a consolidated ``round2_metrics.json``.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from pv_fault_aug.analysis import (
    evaluate_physical_realism_comprehensive,
    extract_failure_examples,
)
from pv_fault_aug.baselines import (
    run_baseline,
    run_random_search_ensemble,
    run_val_selected_ensemble,
)
from pv_fault_aug.config import (
    ExperimentConfig,
    FAULT_CLASSES,
    SUPPORTED_CLASSIFIERS,
    SUPPORTED_GENERATORS,
    SUPPORTED_WEIGHTING_STRATEGIES,
)
from pv_fault_aug.data import (
    construct_scenario,
    load_fault_dataset,
    make_chronological_split,
    make_group_disjoint_split,
    make_nested_group_splits,
    make_split,
    summarize_metadata_groups,
)
from pv_fault_aug.pipeline import ClosedLoopAugmentor, resolve_device
from pv_fault_aug.stats import (
    decompose_variability,
    summarize_nested_paired,
    summarize_paired,
)


ALL_TASKS = (
    "group_summary",
    "leakage_splits",
    "nested_cv",
    "equal_budget",
    "physical_realism",
    "weighting_strategies",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute Solar Energy Round-2 revision experiments."
    )
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/round2"))
    parser.add_argument("--tasks", default="all", help="Comma-separated tasks or 'all'.")
    parser.add_argument(
        "--scenario", default="scarce", choices=["balanced", "imbalanced", "scarce"]
    )
    parser.add_argument("--runs", type=int, default=5, help="Seeds per partition.")
    parser.add_argument("--outer-folds", type=int, default=5, help="Outer folds for nested CV.")
    parser.add_argument("--partition-seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--classifier", default="cnn1d", choices=SUPPORTED_CLASSIFIERS)
    parser.add_argument("--generators", default=",".join(SUPPORTED_GENERATORS))
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--feature-prefix", default=None)
    parser.add_argument("--feature-dim", type=int, default=100)
    parser.add_argument("--scarce-ratio", type=float, default=0.10)
    parser.add_argument(
        "--metadata-columns",
        default="irradiance,temperature,module_id,session_id,date,condition_id",
    )
    parser.add_argument("--module-column", default="module_id")
    parser.add_argument("--session-column", default="session_id")
    parser.add_argument("--date-column", default="date")
    parser.add_argument("--condition-column", default="condition_id")
    parser.add_argument("--nested-group-column", default="module_id")
    parser.add_argument("--voltage-max", type=float, default=None)
    parser.add_argument("--current-max", type=float, default=None)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    config = ExperimentConfig()
    config.data.data_path = args.data_path
    config.data.label_column = args.label_column
    config.data.feature_prefix = args.feature_prefix
    config.data.feature_dim = args.feature_dim
    config.data.scarce_ratio = args.scarce_ratio
    config.data.random_seed = args.partition_seed
    config.data.n_runs = args.runs
    config.data.metadata_columns = tuple(
        c.strip() for c in args.metadata_columns.split(",") if c.strip()
    )
    config.data.module_column = args.module_column
    config.data.session_column = args.session_column
    config.data.date_column = args.date_column
    config.data.condition_column = args.condition_column
    config.scenario = args.scenario
    config.device = args.device
    config.classifier.architecture = args.classifier
    config.generators.names = tuple(
        g.strip() for g in args.generators.split(",") if g.strip()
    )
    if args.quick:
        config.classifier.epochs = 20
        config.classifier.feedback_epochs = 5
        config.classifier.patience = 5
        config.generators.epochs = 10
        config.generators.quick_epochs = 5
        config.framework.max_iterations = 3
        config.framework.gate_eval_runs = 1
        config.mopso.iterations = 10
        config.mopso.swarm_size = 12
        config.mopso.archive_size = 12
    config.validate()
    return config


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.nanmean(arr)), (float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0)


def _fmt_ms(mean: float, std: float, dec: int = 1) -> str:
    return f"{mean:.{dec}f} \\pm {std:.{dec}f}"


def task_group_summary(
    x: np.ndarray,
    y: np.ndarray,
    metadata: dict[str, np.ndarray],
    config: ExperimentConfig,
    output_dir: Path,
    flat_macros: dict[str, str],
) -> dict:
    summary = summarize_metadata_groups(y, metadata, config.data.class_names)
    (output_dir / "group_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for key, col in (
        ("mod", config.data.module_column),
        ("sess", config.data.session_column),
        ("date", config.data.date_column),
        ("cond", config.data.condition_column),
    ):
        if col in summary:
            info = summary[col]
            flat_macros[f"grp_{key}_n"] = str(info["n_groups"])
            flat_macros[f"grp_{key}_range"] = f"{info['min_group_size']}--{info['max_group_size']}"
            flat_macros[f"grp_{key}_med"] = f"{info['median_group_size']:.0f}"
    return summary


def task_leakage_splits(
    x_sc: np.ndarray,
    y_sc: np.ndarray,
    meta_sc: dict[str, np.ndarray],
    label_to_index: dict[str, int],
    config: ExperimentConfig,
    device,
    output_dir: Path,
    flat_macros: dict[str, str],
) -> dict:
    """Compare record-stratified vs group-disjoint (module/session/condition) vs chronological splits."""
    protocols: list[tuple[str, object]] = [
        (
            "record_stratified",
            make_split(x_sc, y_sc, label_to_index, config.data, config.data.random_seed, meta_sc),
        )
    ]
    for proto_name, col in (
        ("module_disjoint", config.data.module_column),
        ("session_disjoint", config.data.session_column),
        ("condition_disjoint", config.data.condition_column),
    ):
        if col in meta_sc:
            try:
                g_split = make_group_disjoint_split(
                    x_sc,
                    y_sc,
                    meta_sc[col],
                    label_to_index,
                    config.data,
                    config.data.random_seed,
                    meta_sc,
                )
                protocols.append((proto_name, g_split))
                if col in g_split.test_metadata:
                    n_heldout = int(len(np.unique(np.asarray(g_split.test_metadata[col]).astype(str))))
                    if proto_name == "module_disjoint":
                        flat_macros["grp_mod_heldout"] = str(n_heldout)
                    elif proto_name == "condition_disjoint":
                        flat_macros["grp_cond_heldout"] = str(n_heldout)
            except ValueError as exc:
                print(f"[skip] {proto_name}: {exc}")
    if config.data.date_column in meta_sc:
        try:
            protocols.append(
                (
                    "chronological",
                    make_chronological_split(
                        x_sc,
                        y_sc,
                        meta_sc[config.data.date_column],
                        label_to_index,
                        config.data,
                        meta_sc,
                    ),
                )
            )
        except ValueError as exc:
            print(f"[skip] chronological: {exc}")

    results: dict[str, dict] = {}
    compare_methods = ("no_augmentation", "static_ensemble", "uncertainty_guided", "proposed")
    for proto_name, split in protocols:
        proto_res: dict[str, dict] = {
            "n_train": int(len(split.y_train)),
            "n_val": int(len(split.y_val)),
            "n_test": int(len(split.y_test)),
            "methods": {},
        }
        method_scores: dict[str, list[float]] = {m: [] for m in compare_methods}
        for run_idx in range(config.data.n_runs):
            seed = config.data.random_seed + run_idx * 100
            for m in compare_methods:
                if m == "proposed":
                    res = ClosedLoopAugmentor(config).run(split, seed)
                    f1 = float(res.final_metrics["f1_macro"])
                else:
                    out = run_baseline(m, config, split, seed, device)
                    f1 = float(out.final_metrics["f1_macro"])
                method_scores[m].append(f1)
        for m in compare_methods:
            mu, sd = _mean_std(method_scores[m])
            proto_res["methods"][m] = {"mean": mu, "std": sd, "runs": method_scores[m]}
        paired_unc = summarize_paired(
            np.asarray(method_scores["proposed"]),
            np.asarray(method_scores["uncertainty_guided"]),
            seed=config.data.random_seed,
        )
        proto_res["paired_vs_uncertainty"] = paired_unc
        results[proto_name] = proto_res

        short_map = {
            "record_stratified": "rec",
            "module_disjoint": "mod",
            "session_disjoint": "sess",
            "condition_disjoint": "cond",
            "chronological": "chron",
        }
        tag = short_map[proto_name]
        flat_macros[f"split_{tag}_noaug"] = _fmt_ms(
            proto_res["methods"]["no_augmentation"]["mean"],
            proto_res["methods"]["no_augmentation"]["std"],
        )
        flat_macros[f"split_{tag}_static"] = _fmt_ms(
            proto_res["methods"]["static_ensemble"]["mean"],
            proto_res["methods"]["static_ensemble"]["std"],
        )
        flat_macros[f"split_{tag}_unc"] = _fmt_ms(
            proto_res["methods"]["uncertainty_guided"]["mean"],
            proto_res["methods"]["uncertainty_guided"]["std"],
        )
        flat_macros[f"split_{tag}_prop"] = _fmt_ms(
            proto_res["methods"]["proposed"]["mean"],
            proto_res["methods"]["proposed"]["std"],
        )
        flat_macros[f"split_{tag}_gain"] = f"{paired_unc['mean_difference']:+.1f}"

    (output_dir / "leakage_splits.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


def task_nested_cv(
    x_sc: np.ndarray,
    y_sc: np.ndarray,
    meta_sc: dict[str, np.ndarray],
    label_to_index: dict[str, int],
    config: ExperimentConfig,
    group_col: str,
    n_outer_folds: int,
    device,
    output_dir: Path,
    flat_macros: dict[str, str],
) -> dict:
    """Multi-partition group-disjoint nested CV with paired CIs & variance decomposition."""
    if group_col not in meta_sc:
        print(f"[skip] nested_cv: metadata column '{group_col}' missing")
        return {}

    splits = make_nested_group_splits(
        x_sc,
        y_sc,
        meta_sc[group_col],
        label_to_index,
        config.data,
        n_outer_folds=n_outer_folds,
        seed=config.data.random_seed,
        metadata=meta_sc,
    )
    methods = ("no_augmentation", "static_ensemble", "uncertainty_guided", "proposed")
    mats = {m: np.zeros((len(splits), config.data.n_runs), dtype=np.float64) for m in methods}

    for fold_idx, split in enumerate(splits):
        for run_idx in range(config.data.n_runs):
            seed = config.data.random_seed + fold_idx * 1000 + run_idx * 100
            for m in methods:
                if m == "proposed":
                    res = ClosedLoopAugmentor(config).run(split, seed)
                    mats[m][fold_idx, run_idx] = res.final_metrics["f1_macro"]
                else:
                    out = run_baseline(m, config, split, seed, device)
                    mats[m][fold_idx, run_idx] = out.final_metrics["f1_macro"]

    report: dict[str, object] = {
        "group_column": group_col,
        "n_outer_folds": len(splits),
        "n_seeds_per_fold": config.data.n_runs,
        "variability": {},
        "paired_vs_proposed": {},
    }
    short = {
        "no_augmentation": "noaug",
        "static_ensemble": "static",
        "uncertainty_guided": "unc",
        "proposed": "prop",
    }
    for m in methods:
        dec = decompose_variability(mats[m])
        report["variability"][m] = dec
        tag = short[m]
        flat_macros[f"ncv_{tag}_mean"] = f"{dec['mean']:.1f}"
        flat_macros[f"ncv_{tag}_tot_sd"] = f"{dec['total_sd']:.2f}"
        flat_macros[f"ncv_{tag}_part_sd"] = f"{dec['partition_sd']:.2f}"
        flat_macros[f"ncv_{tag}_init_sd"] = f"{dec['initialization_sd']:.2f}"

    for m in methods:
        if m == "proposed":
            continue
        pair = summarize_nested_paired(
            mats["proposed"], mats[m], seed=config.data.random_seed
        )
        report["paired_vs_proposed"][m] = pair
        tag = short[m]
        flat_macros[f"ncv_diff_{tag}"] = f"{pair['mean_difference']:+.1f}"
        flat_macros[f"ncv_ci_{tag}"] = (
            f"[{pair['partition_ci_low']:+.1f}, {pair['partition_ci_high']:+.1f}]"
        )

    (output_dir / "nested_cv.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def task_equal_budget(
    split,
    config: ExperimentConfig,
    device,
    output_dir: Path,
    flat_macros: dict[str, str],
) -> dict:
    """Compare baselines under equal accepted-sample AND matched classifier-eval budgets."""
    proposed_f1s, proposed_acc, proposed_evals, proposed_times = [], [], [], []
    for run_idx in range(config.data.n_runs):
        seed = config.data.random_seed + run_idx * 100
        import time

        t0 = time.perf_counter()
        res = ClosedLoopAugmentor(config).run(split, seed)
        proposed_times.append((time.perf_counter() - t0) / 60.0)
        proposed_f1s.append(float(res.final_metrics["f1_macro"]))
        proposed_acc.append(int(len(res.accepted_y)))
        proposed_evals.append(int(res.total_classifier_evals))

    matched_budget = max(200, int(round(float(np.mean(proposed_acc)))))
    matched_evals = max(10, int(round(float(np.mean(proposed_evals)))))

    report: dict[str, dict] = {
        "matched_accepted_budget": matched_budget,
        "matched_classifier_evals": matched_evals,
        "methods": {
            "proposed": {
                "f1_mean": _mean_std(proposed_f1s)[0],
                "f1_std": _mean_std(proposed_f1s)[1],
                "accepted_mean": float(np.mean(proposed_acc)),
                "evals_mean": float(np.mean(proposed_evals)),
                "time_min_mean": float(np.mean(proposed_times)),
                "runs": proposed_f1s,
            }
        },
    }

    baselines = (
        ("oneshot_ddpm", "ddpm"),
        ("static_ensemble", "static"),
        ("uncertainty_guided", "unc"),
        ("random_search_ensemble", "rand"),
        ("val_selected_ensemble", "valsel"),
    )
    for method_name, tag in baselines:
        f1s, accs, evals, times = [], [], [], []
        for run_idx in range(config.data.n_runs):
            seed = config.data.random_seed + run_idx * 100
            if method_name == "random_search_ensemble":
                out = run_random_search_ensemble(
                    config, split, seed, device, budget=matched_budget, eval_budget=matched_evals
                )
            elif method_name == "val_selected_ensemble":
                out = run_val_selected_ensemble(
                    config, split, seed, device, budget=matched_budget, eval_budget=matched_evals
                )
            elif method_name == "uncertainty_guided":
                per_round = max(28, matched_budget // min(config.framework.max_iterations, 10))
                out = run_baseline(method_name, config, split, seed, device, budget=per_round)
            else:
                out = run_baseline(method_name, config, split, seed, device, budget=matched_budget)
            f1s.append(float(out.final_metrics["f1_macro"]))
            accs.append(int(out.accepted_samples))
            evals.append(int(out.classifier_evals))
            times.append(out.elapsed_sec / 60.0)
        mu, sd = _mean_std(f1s)
        paired = summarize_paired(np.asarray(proposed_f1s), np.asarray(f1s), seed=config.data.random_seed)
        report["methods"][method_name] = {
            "f1_mean": mu,
            "f1_std": sd,
            "accepted_mean": float(np.mean(accs)),
            "evals_mean": float(np.mean(evals)),
            "time_min_mean": float(np.mean(times)),
            "paired_diff_vs_proposed": paired,
            "runs": f1s,
        }
        flat_macros[f"eqb_{tag}_f1"] = _fmt_ms(mu, sd)
        flat_macros[f"eqb_{tag}_evals"] = f"{np.mean(evals):.0f}"
        flat_macros[f"eqb_{tag}_acc"] = f"{np.mean(accs):.0f}"
        flat_macros[f"eqb_{tag}_ci"] = f"[{paired['ci_low']:+.1f}, {paired['ci_high']:+.1f}]"

    flat_macros["eqb_prop_f1"] = _fmt_ms(*_mean_std(proposed_f1s))
    flat_macros["eqb_prop_evals"] = f"{matched_evals}"
    flat_macros["eqb_prop_acc"] = f"{matched_budget}"

    (output_dir / "equal_budget.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def task_physical_realism(
    split,
    config: ExperimentConfig,
    args: argparse.Namespace,
    output_dir: Path,
    flat_macros: dict[str, str],
) -> dict:
    """Comprehensive 7-class & per-generator physical realism, memorization, and failure audit."""
    runner = ClosedLoopAugmentor(config)
    result = runner.run(split, seed=config.data.random_seed)
    audit = evaluate_physical_realism_comprehensive(
        split.x_train,
        split.y_train,
        split.x_test,
        split.y_test,
        result.accepted_x,
        result.accepted_y,
        result.accepted_source,
        config.data.class_names,
        voltage_max=args.voltage_max,
        current_max=args.current_max,
    )
    failures = extract_failure_examples(
        result.rejected_gate1_x,
        result.rejected_gate1_y,
        result.rejected_gate1_source,
        result.rejected_gate2_x,
        result.rejected_gate2_y,
        result.rejected_gate2_source,
        result.accepted_x,
        result.accepted_y,
        result.accepted_source,
        config.data.class_names,
        top_k=5,
    )
    payload = {"audit": audit, "failures": failures}
    (output_dir / "physical_realism_full.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    for row in audit["per_class"]:
        cname = row["class"].lower().replace("+", "_")
        flat_macros[f"phys_{cname}_mmd"] = f"{row['mmd']:.3f}"
        flat_macros[f"phys_{cname}_wd"] = f"{row['wd']:.3f}"
        flat_macros[f"phys_{cname}_cov"] = f"{row['coverage']:.2f}"
        flat_macros[f"phys_{cname}_rmse"] = f"{row['gen_physics_rmse']:.3f}"
        flat_macros[f"phys_{cname}_mono"] = f"{row['gen_mono_viol_pct']:.2f}"
        flat_macros[f"phys_{cname}_nnr"] = f"{row['nn_distance_ratio']:.2f}"
    for row in audit["per_generator"]:
        gname = row["generator"].lower()
        flat_macros[f"genp_{gname}_mmd"] = f"{row['mmd_mean']:.3f}"
        flat_macros[f"genp_{gname}_wd"] = f"{row['wd_mean']:.3f}"
        flat_macros[f"genp_{gname}_rmse"] = f"{row['physics_rmse_mean']:.3f}"
        flat_macros[f"genp_{gname}_mono"] = f"{row['mono_viol_pct']:.2f}"
        flat_macros[f"genp_{gname}_nnr"] = f"{row['nn_distance_ratio']:.2f}"
    total_g1_rej = sum(h.gate1_rejected for h in result.history)
    total_g2_rej = sum(h.gate2_rejected for h in result.history)
    total_acc = int(len(result.accepted_y))
    total_cand = max(total_acc + total_g1_rej + total_g2_rej, 1)
    flat_macros["gate1_rej_rate"] = f"{100.0 * total_g1_rej / total_cand:.1f}"
    flat_macros["gate2_rej_rate"] = f"{100.0 * total_g2_rej / max(total_cand - total_g1_rej, 1):.1f}"
    mem = audit["overall_memorization"]
    flat_macros["mem_nn_ratio"] = f"{mem['nn_distance_ratio']:.2f}"
    flat_macros["mem_neardup"] = f"{mem['near_duplicate_rate_pct']:.1f}"
    return payload


def task_weighting_strategies(
    split,
    config: ExperimentConfig,
    output_dir: Path,
    flat_macros: dict[str, str],
) -> dict:
    """Compare MOPSO against softmax, bandit-UCB, greedy, and validation-only weighting."""
    report: dict[str, dict] = {}
    short = {
        "mopso": "mopso",
        "softmax": "softmax",
        "bandit_ucb": "bandit",
        "greedy": "greedy",
        "validation_only": "valonly",
    }
    mopso_f1s: list[float] = []
    round_weights_trace: list[dict] = []

    for strategy in SUPPORTED_WEIGHTING_STRATEGIES:
        cfg = replace(
            config,
            framework=replace(config.framework, weighting_strategy=strategy),
        )
        f1s, iters, max_ws, entropies, arch_sizes, conv_iters = [], [], [], [], [], []
        for run_idx in range(config.data.n_runs):
            seed = config.data.random_seed + run_idx * 100
            res = ClosedLoopAugmentor(cfg).run(split, seed)
            f1s.append(float(res.final_metrics["f1_macro"]))
            iters.append(float(len(res.history)))
            if res.history:
                last_w = np.asarray(list(res.history[-1].global_weights.values()), dtype=float)
                max_ws.append(float(last_w.max()))
                entropies.append(float(-np.sum(last_w * np.log(last_w + 1e-12))))
                arch_sizes.append(float(np.mean([h.mopso_archive_size for h in res.history])))
                for h in res.history:
                    if h.mopso_convergence:
                        scores = [float(step["best_tchebycheff"]) for step in h.mopso_convergence]
                        final_s = scores[-1]
                        tol = max(abs(final_s) * 0.01, 1e-4)
                        conv_step = next(
                            (
                                int(step["mopso_iter"])
                                for step in h.mopso_convergence
                                if abs(float(step["best_tchebycheff"]) - final_s) <= tol
                            ),
                            int(h.mopso_convergence[-1]["mopso_iter"]),
                        )
                        conv_iters.append(float(conv_step))
                if strategy == "mopso" and run_idx == 0:
                    round_weights_trace = [
                        {
                            "round": h.iteration + 1,
                            "archive_size": h.mopso_archive_size,
                            "best_tchebycheff": h.mopso_best_tchebycheff,
                            **h.global_weights,
                        }
                        for h in res.history
                    ]
        if strategy == "mopso":
            mopso_f1s = f1s
        mu, sd = _mean_std(f1s)
        it_mu, it_sd = _mean_std(iters)
        report[strategy] = {
            "f1_mean": mu,
            "f1_std": sd,
            "iterations_mean": it_mu,
            "iterations_std": it_sd,
            "final_max_weight_mean": float(np.mean(max_ws)) if max_ws else float("nan"),
            "final_entropy_mean": float(np.mean(entropies)) if entropies else float("nan"),
            "mean_archive_size": float(np.mean(arch_sizes)) if arch_sizes else 0.0,
            "mean_convergence_iter": float(np.mean(conv_iters)) if conv_iters else 0.0,
            "runs": f1s,
        }
        tag = short[strategy]
        flat_macros[f"wstrat_{tag}_f1"] = _fmt_ms(mu, sd)
        flat_macros[f"wstrat_{tag}_iter"] = _fmt_ms(it_mu, it_sd)
        flat_macros[f"wstrat_{tag}_maxw"] = f"{report[strategy]['final_max_weight_mean']:.2f}"
        flat_macros[f"wstrat_{tag}_ent"] = f"{report[strategy]['final_entropy_mean']:.2f}"

    for strategy in SUPPORTED_WEIGHTING_STRATEGIES:
        if strategy != "mopso" and mopso_f1s:
            paired = summarize_paired(
                np.asarray(mopso_f1s),
                np.asarray(report[strategy]["runs"]),
                seed=config.data.random_seed,
            )
            report[strategy]["paired_vs_mopso"] = paired
            tag = short[strategy]
            flat_macros[f"wstrat_{tag}_ci"] = (
                f"[{paired['ci_low']:+.1f}, {paired['ci_high']:+.1f}]"
            )

    if "mopso" in report:
        flat_macros["mopso_arch_mean"] = f"{report['mopso']['mean_archive_size']:.1f}"
        flat_macros["mopso_conv_iter"] = f"{report['mopso']['mean_convergence_iter']:.0f}"
    if round_weights_trace:
        gen_tag = {
            "wgan_gp": "wgangp",
            "ctgan": "ctgan",
            "cvae": "cvae",
            "vaegan": "vaegan",
            "ddpm": "ddpm",
            "cddpm": "cddpm",
        }
        pick_indices = {
            "r1": 0,
            "r5": min(4, len(round_weights_trace) - 1),
            "r10": min(9, len(round_weights_trace) - 1),
            "rfin": len(round_weights_trace) - 1,
        }
        for rtag, ridx in pick_indices.items():
            row = round_weights_trace[ridx]
            for gkey, gtag in gen_tag.items():
                if gkey in row:
                    flat_macros[f"rw_{rtag}_{gtag}"] = f"{row[gkey]:.3f}"

    (output_dir / "weighting_strategies.json").write_text(
        json.dumps({"strategies": report, "mopso_round_weights": round_weights_trace}, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    args = parse_args()
    config = build_config(args)
    device = resolve_device(config.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as fh:
        json.dump(asdict(config), fh, default=str, indent=2)

    tasks = (
        ALL_TASKS
        if args.tasks.strip().lower() == "all"
        else tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    )
    unknown = sorted(set(tasks) - set(ALL_TASKS))
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}. Choose from {ALL_TASKS}")

    x, y, label_to_index, metadata = load_fault_dataset(config.data)
    x_sc, y_sc, meta_sc = construct_scenario(
        x, y, config.scenario, config.data, config.data.random_seed, metadata
    )
    shared_split = make_split(
        x_sc, y_sc, label_to_index, config.data, config.data.random_seed, meta_sc
    )

    flat_macros: dict[str, str] = {}
    all_out: dict[str, object] = {}

    if "group_summary" in tasks:
        all_out["group_summary"] = task_group_summary(
            x, y, metadata, config, args.output_dir, flat_macros
        )
    if "leakage_splits" in tasks:
        all_out["leakage_splits"] = task_leakage_splits(
            x_sc, y_sc, meta_sc, label_to_index, config, device, args.output_dir, flat_macros
        )
    if "nested_cv" in tasks:
        all_out["nested_cv"] = task_nested_cv(
            x_sc,
            y_sc,
            meta_sc,
            label_to_index,
            config,
            args.nested_group_column,
            args.outer_folds,
            device,
            args.output_dir,
            flat_macros,
        )
    if "equal_budget" in tasks:
        all_out["equal_budget"] = task_equal_budget(
            shared_split, config, device, args.output_dir, flat_macros
        )
    if "physical_realism" in tasks:
        all_out["physical_realism"] = task_physical_realism(
            shared_split, config, args, args.output_dir, flat_macros
        )
    if "weighting_strategies" in tasks:
        all_out["weighting_strategies"] = task_weighting_strategies(
            shared_split, config, args.output_dir, flat_macros
        )

    (args.output_dir / "round2_metrics.json").write_text(
        json.dumps({"macros": flat_macros, "details": all_out}, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"Round-2 experiment outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
