from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json

import numpy as np
import torch

from .allocation import (
    build_allocation_plan,
    compute_class_quotas,
    compute_difficulty_weights,
    compute_probing_quotas,
)
from .config import ExperimentConfig
from .data import DatasetSplit
from .feedback import compute_feedback
from .metrics import classification_metrics, feature_center, per_class_f1
from .models.classifier import predict_proba, train_classifier
from .models.generators import build_generators
from .mopso import BanditState, select_generator_weights
from .screening import (
    dual_gate_screen,
    evaluate_round_f1_gain,
    merge_candidates,
    rbf_mmd,
)


@dataclass
class IterationRecord:
    iteration: int
    f1_macro: float
    f1_gain: float
    accepted_samples: int
    feature_center_drift: float
    class_quotas: dict[int, int]
    difficulty_weights: list[float]
    global_weights: dict[str, float]
    accepted_counts_by_source: dict[str, int]
    mopso_archive_size: int = 0
    mopso_best_tchebycheff: float | None = None
    mopso_convergence: list[dict[str, float | int | list[float]]] = field(
        default_factory=list
    )
    gate1_rejected: int = 0
    gate2_rejected: int = 0
    classifier_evals: int = 0


@dataclass
class ClosedLoopResult:
    final_metrics: dict[str, float]
    per_class_f1: dict[str, float]
    history: list[IterationRecord]
    test_prob: np.ndarray | None = None
    test_pred: np.ndarray | None = None
    accepted_x: np.ndarray | None = None
    accepted_y: np.ndarray | None = None
    accepted_source: np.ndarray | None = None
    rejected_gate1_x: np.ndarray | None = None
    rejected_gate1_y: np.ndarray | None = None
    rejected_gate1_source: np.ndarray | None = None
    rejected_gate2_x: np.ndarray | None = None
    rejected_gate2_y: np.ndarray | None = None
    rejected_gate2_source: np.ndarray | None = None
    total_classifier_evals: int = 0
    model: object | None = None


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _json_ready(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class ClosedLoopAugmentor:
    def __init__(self, config: ExperimentConfig) -> None:
        config.validate()
        self.config = config
        self.device = resolve_device(config.device)

    def _probing_scores(
        self,
        generators,
        probing_quotas: dict[int, int],
        x_aug: np.ndarray,
        y_aug: np.ndarray,
        x_real: np.ndarray,
        y_real: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        input_dim: int,
        n_classes: int,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Per-generator MMD and validation-F1 scores for MOPSO.

        Each generator receives one probing set drawn from the provisional
        quotas. MMD_m compares that set with the real samples P_{r,k}
        (Eq. mopso_mmd), while the temporary classifier is trained on D_aug
        plus the probing set for the feedback evaluation epochs, as described
        in Section 3.3.
        """
        mmd_scores: dict[str, float] = {}
        f1_scores: dict[str, float] = {}

        for generator in generators:
            probing = generator.sample_many(probing_quotas)
            if len(probing.labels) == 0:
                mmd_scores[generator.name] = float("inf")
                f1_scores[generator.name] = 0.0
                continue

            class_mmd: list[float] = []
            for class_id in range(n_classes):
                real_mask = y_real == class_id
                probe_mask = probing.labels == class_id
                if np.any(real_mask) and np.any(probe_mask):
                    class_mmd.append(rbf_mmd(x_real[real_mask], probing.samples[probe_mask]))
            mmd_scores[generator.name] = (
                float(np.mean(class_mmd)) if class_mmd else float("inf")
            )

            x_probe = np.vstack([x_aug, probing.samples])
            y_probe = np.concatenate([y_aug, probing.labels])
            probe_classifier = train_classifier(
                x_probe,
                y_probe,
                x_val,
                y_val,
                input_dim,
                n_classes,
                self.config.classifier,
                self.device,
                epochs=self.config.classifier.feedback_epochs,
                architecture=self.config.classifier.architecture,
            )
            probe_prob = predict_proba(probe_classifier, x_val, self.device)
            probe_pred = probe_prob.argmax(axis=1)
            f1_scores[generator.name] = classification_metrics(
                y_val, probe_pred, probe_prob, n_classes
            )["f1_macro"]

        return mmd_scores, f1_scores

    def run(self, split: DatasetSplit, seed: int) -> ClosedLoopResult:
        torch.manual_seed(seed)
        np.random.seed(seed)

        n_classes = len(split.label_to_index)
        input_dim = split.x_train.shape[1]
        x_aug = split.x_train.copy()
        y_aug = split.y_train.copy()
        framework = self.config.framework

        generators = (
            []
            if framework.max_iterations == 0
            else build_generators(input_dim, n_classes, self.config.generators, self.device)
        )
        generator_names = [g.name for g in generators]
        uniform_weights = (
            np.ones(len(generator_names), dtype=np.float64) / len(generator_names)
            if generator_names
            else np.empty(0, dtype=np.float64)
        )
        # s_{m,k}^{(0)} = 1 for every generator and class.
        contribution_scores = {
            name: np.ones(n_classes, dtype=np.float64) for name in generator_names
        }
        global_weights = uniform_weights.copy()
        bandit_state = BanditState(
            counts=np.zeros(len(generator_names), dtype=np.float64),
            reward_sums=np.zeros(len(generator_names), dtype=np.float64),
            total_pulls=0,
        )
        history: list[IterationRecord] = []
        accepted_x_parts: list[np.ndarray] = []
        accepted_y_parts: list[np.ndarray] = []
        accepted_src_parts: list[np.ndarray] = []
        rejected_g1_x: list[np.ndarray] = []
        rejected_g1_y: list[np.ndarray] = []
        rejected_g1_src: list[np.ndarray] = []
        rejected_g2_x: list[np.ndarray] = []
        rejected_g2_y: list[np.ndarray] = []
        rejected_g2_src: list[np.ndarray] = []
        total_classifier_evals = 0
        previous_center = feature_center(x_aug)
        recent_round_gains: list[float] = []

        gen_epochs = self.config.generators.training_epochs()

        for iteration in range(framework.max_iterations):
            round_classifier_evals = 0
            for generator in generators:
                generator.fit(x_aug, y_aug, epochs=gen_epochs)

            classifier = train_classifier(
                x_aug,
                y_aug,
                split.x_val,
                split.y_val,
                input_dim,
                n_classes,
                self.config.classifier,
                self.device,
                architecture=self.config.classifier.architecture,
            )
            round_classifier_evals += 1
            val_prob = predict_proba(classifier, split.x_val, self.device)
            val_pred = val_prob.argmax(axis=1)
            val_metrics = classification_metrics(split.y_val, val_pred, val_prob, n_classes)
            feedback = compute_feedback(
                classifier,
                split.x_val,
                split.y_val,
                x_aug,
                y_aug,
                n_classes,
                self.device,
            )

            difficulty_weights = compute_difficulty_weights(feedback, framework)
            probing_quotas = compute_probing_quotas(difficulty_weights, framework)

            mopso_result = None
            if framework.use_feedback_allocation and generator_names:
                mmd_scores, f1_scores = self._probing_scores(
                    generators,
                    probing_quotas,
                    x_aug,
                    y_aug,
                    split.x_train,
                    split.y_train,
                    split.x_val,
                    split.y_val,
                    input_dim,
                    n_classes,
                )
                round_classifier_evals += len(generators)
                global_weights, mopso_result = select_generator_weights(
                    framework.weighting_strategy,
                    generator_names,
                    mmd_scores,
                    f1_scores,
                    self.config.mopso,
                    seed=seed + iteration,
                    bandit_state=bandit_state,
                    temperature=framework.softmax_temperature,
                    exploration=framework.bandit_exploration,
                )
            else:
                # The "w/o feedback" ablation fixes both class quotas and
                # generator weights: no MOPSO probing is performed.
                global_weights = uniform_weights.copy()

            allocation = build_allocation_plan(
                feedback,
                generator_names,
                global_weights,
                contribution_scores,
                framework,
            )

            generated = [
                generator.sample_many(allocation.generator_class_quotas[generator.name])
                for generator in generators
            ]
            candidates = merge_candidates(generated, input_dim)
            gate_seed_base = seed * 10_000 + iteration * 100
            x_before = x_aug
            y_before = y_aug
            screened = dual_gate_screen(
                x_before,
                y_before,
                split.x_train,
                split.y_train,
                split.x_val,
                split.y_val,
                candidates,
                input_dim,
                n_classes,
                self.config.classifier,
                framework,
                self.device,
                gate_seed_base,
            )
            round_classifier_evals += screened.n_classifier_evals

            if screened.gate1_rejected_x is not None and len(screened.gate1_rejected_y) > 0:
                rejected_g1_x.append(screened.gate1_rejected_x)
                rejected_g1_y.append(screened.gate1_rejected_y)
                rejected_g1_src.append(screened.gate1_rejected_source)
            if screened.gate2_rejected_x is not None and len(screened.gate2_rejected_y) > 0:
                rejected_g2_x.append(screened.gate2_rejected_x)
                rejected_g2_y.append(screened.gate2_rejected_y)
                rejected_g2_src.append(screened.gate2_rejected_source)

            if len(screened.accepted_y) > 0:
                x_candidate = np.vstack([x_before, screened.accepted_x])
                y_candidate = np.concatenate([y_before, screened.accepted_y])
            else:
                x_candidate, y_candidate = x_before, y_before

            round_f1_gain, round_f1 = evaluate_round_f1_gain(
                x_before,
                y_before,
                x_candidate,
                y_candidate,
                split.x_val,
                split.y_val,
                input_dim,
                n_classes,
                self.config.classifier,
                framework,
                self.device,
                gate_seed_base,
                base_macro_f1=screened.base_macro_f1,
                fallback_f1=val_metrics["f1_macro"] / 100.0,
            )
            if len(y_candidate) != len(y_before):
                round_classifier_evals += framework.gate_eval_runs
                if not screened.base_macro_f1:
                    round_classifier_evals += framework.gate_eval_runs

            # The w/o dual-gate ablation retains the round-level F1-gain
            # acceptance criterion of the convergence module: a round whose
            # accepted candidates deteriorate validation F1-macro is discarded.
            if (
                not framework.use_dual_gate
                and round_f1_gain < -framework.stop_f1_deterioration
            ):
                x_aug, y_aug = x_before, y_before
                round_f1 -= round_f1_gain
                round_accepted_y = np.empty(0, dtype=np.int64)
                round_accepted_source = np.empty(0, dtype=object)
                round_accepted_counts_by_source: dict[str, int] = {}
            else:
                x_aug, y_aug = x_candidate, y_candidate
                round_accepted_y = screened.accepted_y
                round_accepted_source = screened.accepted_source
                round_accepted_counts_by_source = screened.accepted_counts_by_source
                if len(screened.accepted_y) > 0:
                    accepted_x_parts.append(screened.accepted_x)
                    accepted_y_parts.append(screened.accepted_y)
                    accepted_src_parts.append(screened.accepted_source)

            current_center = feature_center(x_aug)
            drift = float(np.linalg.norm(current_center - previous_center))
            previous_center = current_center

            if framework.use_feedback_allocation:
                generated_counts = {
                    name: np.bincount(result.labels, minlength=n_classes).astype(
                        np.float64
                    )
                    for name, result in zip(generator_names, generated)
                }
                accepted_counts = {
                    name: np.bincount(
                        round_accepted_y[round_accepted_source == name],
                        minlength=n_classes,
                    ).astype(np.float64)
                    for name in generator_names
                }
                beta = framework.contribution_smoothing
                for name in generator_names:
                    for class_id in range(n_classes):
                        generated_k = generated_counts[name][class_id]
                        accepted_k = accepted_counts[name][class_id]
                        if generated_k <= 0:
                            contribution_scores[name][class_id] = 1.0
                        else:
                            contribution_scores[name][class_id] = (
                                accepted_k + beta
                            ) / (generated_k + 2.0 * beta)

            total_classifier_evals += round_classifier_evals
            recent_round_gains.append(round_f1_gain)
            g1_rej_count = (
                int(len(screened.gate1_rejected_y))
                if screened.gate1_rejected_y is not None
                else 0
            )
            g2_rej_count = (
                int(len(screened.gate2_rejected_y))
                if screened.gate2_rejected_y is not None
                else 0
            )
            history.append(
                IterationRecord(
                    iteration=iteration,
                    f1_macro=round_f1 * 100.0,
                    f1_gain=round_f1_gain * 100.0,
                    accepted_samples=int(len(round_accepted_y)),
                    feature_center_drift=drift,
                    class_quotas=allocation.class_quotas,
                    difficulty_weights=allocation.difficulty_weights.tolist(),
                    global_weights={
                        name: float(global_weights[i])
                        for i, name in enumerate(generator_names)
                    },
                    accepted_counts_by_source=round_accepted_counts_by_source,
                    mopso_archive_size=(
                        mopso_result.archive_size if mopso_result is not None else 0
                    ),
                    mopso_best_tchebycheff=(
                        float(mopso_result.convergence_history[-1]["best_tchebycheff"])
                        if mopso_result is not None and mopso_result.convergence_history
                        else None
                    ),
                    mopso_convergence=(
                        mopso_result.convergence_history
                        if mopso_result is not None
                        else []
                    ),
                    gate1_rejected=g1_rej_count,
                    gate2_rejected=g2_rej_count,
                    classifier_evals=round_classifier_evals,
                )
            )

            if framework.use_convergence_control:
                window = recent_round_gains[-framework.f1_saturation_window :]
                f1_saturated = (
                    len(window) >= framework.f1_saturation_window
                    and all(
                        -framework.stop_f1_deterioration
                        <= gain
                        < framework.stop_f1_saturation
                        for gain in window
                    )
                )
                center_converged = drift <= framework.center_drift_threshold
                if framework.stop_rule == "joint":
                    should_stop = f1_saturated and center_converged
                else:
                    should_stop = f1_saturated or center_converged
                if should_stop:
                    break

        final_classifier = train_classifier(
            x_aug,
            y_aug,
            split.x_val,
            split.y_val,
            input_dim,
            n_classes,
            self.config.classifier,
            self.device,
            architecture=self.config.classifier.architecture,
        )
        total_classifier_evals += 1
        test_prob = predict_proba(final_classifier, split.x_test, self.device)
        test_pred = test_prob.argmax(axis=1)
        final_metrics = classification_metrics(split.y_test, test_pred, test_prob, n_classes)
        class_f1 = per_class_f1(split.y_test, test_pred, n_classes)
        per_class = {
            split.index_to_label[idx]: float(class_f1[idx]) for idx in range(n_classes)
        }

        def _cat_x(parts: list[np.ndarray]) -> np.ndarray:
            return (
                np.vstack(parts)
                if parts
                else np.empty((0, input_dim), dtype=np.float32)
            )

        def _cat_y(parts: list[np.ndarray]) -> np.ndarray:
            return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

        def _cat_s(parts: list[np.ndarray]) -> np.ndarray:
            return np.concatenate(parts) if parts else np.empty(0, dtype=object)

        return ClosedLoopResult(
            final_metrics=final_metrics,
            per_class_f1=per_class,
            history=history,
            test_prob=test_prob,
            test_pred=test_pred,
            accepted_x=_cat_x(accepted_x_parts),
            accepted_y=_cat_y(accepted_y_parts),
            accepted_source=_cat_s(accepted_src_parts),
            rejected_gate1_x=_cat_x(rejected_g1_x),
            rejected_gate1_y=_cat_y(rejected_g1_y),
            rejected_gate1_source=_cat_s(rejected_g1_src),
            rejected_gate2_x=_cat_x(rejected_g2_x),
            rejected_gate2_y=_cat_y(rejected_g2_y),
            rejected_gate2_source=_cat_s(rejected_g2_src),
            total_classifier_evals=total_classifier_evals,
            model=final_classifier,
        )

    def save_result(self, result: ClosedLoopResult, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "final_metrics": result.final_metrics,
            "per_class_f1": result.per_class_f1,
            "total_classifier_evals": result.total_classifier_evals,
            "history": [asdict(row) for row in result.history],
        }
        with (output_dir / "closed_loop_result.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=_json_ready, indent=2)
        arrays = {}
        if result.test_prob is not None:
            arrays["test_prob"] = result.test_prob
        if result.test_pred is not None:
            arrays["test_pred"] = result.test_pred
        if result.accepted_x is not None:
            arrays["accepted_x"] = result.accepted_x
            arrays["accepted_y"] = result.accepted_y
        if result.accepted_source is not None:
            arrays["accepted_source"] = result.accepted_source
        if result.rejected_gate1_x is not None and len(result.rejected_gate1_y) > 0:
            arrays["rejected_gate1_x"] = result.rejected_gate1_x
            arrays["rejected_gate1_y"] = result.rejected_gate1_y
        if result.rejected_gate2_x is not None and len(result.rejected_gate2_y) > 0:
            arrays["rejected_gate2_x"] = result.rejected_gate2_x
            arrays["rejected_gate2_y"] = result.rejected_gate2_y
        if arrays:
            np.savez_compressed(output_dir / "run_arrays.npz", **arrays)

        history_path = output_dir / "iteration_history.csv"
        with history_path.open("w", encoding="utf-8") as fh:
            fh.write(
                "iteration,f1_macro,f1_gain,accepted_samples,feature_center_drift,"
                "mopso_archive_size,gate1_rejected,gate2_rejected,classifier_evals\n"
            )
            for row in result.history:
                fh.write(
                    f"{row.iteration},{row.f1_macro:.6f},{row.f1_gain:.6f},"
                    f"{row.accepted_samples},{row.feature_center_drift:.8f},"
                    f"{row.mopso_archive_size},{row.gate1_rejected},"
                    f"{row.gate2_rejected},{row.classifier_evals}\n"
                )