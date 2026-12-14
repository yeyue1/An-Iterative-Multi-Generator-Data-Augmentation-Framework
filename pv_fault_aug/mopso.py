from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import MopsoConfig


ObjectiveFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class MopsoResult:
    weights: np.ndarray
    objectives: np.ndarray
    archive_weights: np.ndarray
    archive_objectives: np.ndarray
    archive_size: int = 0
    convergence_history: list[dict[str, float | int | list[float]]] = field(
        default_factory=list
    )


def _normalize_simplex(x: np.ndarray, lower_bound: float = 1e-8) -> np.ndarray:
    x = np.maximum(x, lower_bound)
    return x / x.sum()


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def _nondominated(points: np.ndarray) -> np.ndarray:
    keep = np.ones(len(points), dtype=bool)
    for i in range(len(points)):
        if not keep[i]:
            continue
        for j in range(len(points)):
            if i != j and _dominates(points[j], points[i]):
                keep[i] = False
                break
    return keep


def _scalar_score_with_bounds(
    objectives: np.ndarray,
    ideal: np.ndarray,
    nadir: np.ndarray,
) -> np.ndarray:
    """Equal-weight normalized Tchebycheff scalarization given reference bounds."""
    scaled = np.abs(objectives - ideal) / np.maximum(nadir - ideal, 1e-12)
    return scaled.max(axis=1)


def _scalar_score(objectives: np.ndarray) -> np.ndarray:
    """Equal-weight normalized Tchebycheff scalarization over the archive.

    Each objective is divided by its ideal-nadir range of the current archive
    and the largest normalized deviation is minimised, following Eq.
    (mopso_select) of the manuscript.  The constant lambda_j = 1/3 does not
    change the argmin and is therefore omitted.
    """
    ideal = objectives.min(axis=0)
    nadir = objectives.max(axis=0)
    return _scalar_score_with_bounds(objectives, ideal, nadir)


class MOPSO:
    """A compact MOPSO implementation for generator-weight optimization.

    Initialization: symmetric Dirichlet(1, ..., 1) on the probability simplex.
    Bounds: component-wise lower floor ``weight_lower_bound`` followed by L1
    simplex projection after every position update.
    Archive management: external non-dominated archive truncated to
    ``config.archive_size`` by lowest normalized Tchebycheff score.
    """

    def __init__(self, config: MopsoConfig, seed: int = 42) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)

    def optimize(self, n_weights: int, objective_fn: ObjectiveFn) -> MopsoResult:
        positions = self.rng.dirichlet(np.ones(n_weights), size=self.config.swarm_size)
        velocities = self.rng.normal(0.0, 0.05, size=positions.shape)
        objectives = np.vstack([objective_fn(p) for p in positions])

        pbest = positions.copy()
        pbest_obj = objectives.copy()
        non_dominated = _nondominated(objectives)
        archive_pos = positions[non_dominated]
        archive_obj = objectives[non_dominated]
        convergence_history: list[dict[str, float | int | list[float]]] = []

        for step in range(self.config.iterations):
            ideal = archive_obj.min(axis=0)
            nadir = archive_obj.max(axis=0)
            archive_scores = _scalar_score_with_bounds(archive_obj, ideal, nadir)
            leader_idx = int(np.argmin(archive_scores))
            leader = archive_pos[leader_idx]

            r1 = self.rng.random(positions.shape)
            r2 = self.rng.random(positions.shape)
            velocities = (
                self.config.inertia * velocities
                + self.config.cognitive * r1 * (pbest - positions)
                + self.config.social * r2 * (leader - positions)
            )
            positions = np.vstack(
                [
                    _normalize_simplex(p, lower_bound=self.config.weight_lower_bound)
                    for p in positions + velocities
                ]
            )
            objectives = np.vstack([objective_fn(p) for p in positions])

            # Compare particle vs. pbest using the current archive's ideal/nadir
            # normalization so mutually non-dominated ties break meaningfully.
            cand_scores = _scalar_score_with_bounds(objectives, ideal, nadir)
            pbest_scores = _scalar_score_with_bounds(pbest_obj, ideal, nadir)
            for i in range(len(positions)):
                if _dominates(objectives[i], pbest_obj[i]) or (
                    not _dominates(pbest_obj[i], objectives[i])
                    and cand_scores[i] < pbest_scores[i]
                ):
                    pbest[i] = positions[i]
                    pbest_obj[i] = objectives[i]

            merged_pos = np.vstack([archive_pos, positions])
            merged_obj = np.vstack([archive_obj, objectives])
            keep = _nondominated(merged_obj)
            archive_pos = merged_pos[keep]
            archive_obj = merged_obj[keep]
            if len(archive_pos) > self.config.archive_size:
                order = np.argsort(_scalar_score(archive_obj))[: self.config.archive_size]
                archive_pos = archive_pos[order]
                archive_obj = archive_obj[order]

            step_scores = _scalar_score(archive_obj)
            convergence_history.append(
                {
                    "mopso_iter": int(step + 1),
                    "archive_size": int(len(archive_pos)),
                    "best_tchebycheff": float(step_scores.min()),
                    "ideal": archive_obj.min(axis=0).tolist(),
                    "nadir": archive_obj.max(axis=0).tolist(),
                }
            )

        best_idx = int(np.argmin(_scalar_score(archive_obj)))
        return MopsoResult(
            weights=archive_pos[best_idx],
            objectives=archive_obj[best_idx],
            archive_weights=archive_pos,
            archive_objectives=archive_obj,
            archive_size=int(len(archive_pos)),
            convergence_history=convergence_history,
        )


def optimize_generator_weights(
    generator_names: list[str],
    mmd_scores: dict[str, float],
    validation_f1_scores: dict[str, float],
    config: MopsoConfig,
    seed: int,
) -> MopsoResult:
    """Optimize the global generator weights.

    The objective set follows Eqs. (mopso_mmd_agg)--(mopso_entropy).  The
    entropy objective f_3 can be disabled for the corresponding sensitivity
    row, in which case the Tchebycheff selection operates on two objectives.
    """
    names = list(generator_names)

    def objective(weights: np.ndarray) -> np.ndarray:
        mmd = sum(weights[i] * mmd_scores.get(names[i], 1.0) for i in range(len(names)))
        validation_f1 = sum(
            weights[i] * validation_f1_scores.get(names[i], 0.0) for i in range(len(names))
        )
        values = [mmd, -validation_f1]
        if config.use_entropy_objective:
            entropy_objective = float(np.sum(weights * np.log(weights + 1e-12)))
            values.append(entropy_objective)
        return np.asarray(values, dtype=np.float64)

    return MOPSO(config, seed=seed).optimize(len(names), objective)


@dataclass
class BanditState:
    counts: np.ndarray
    reward_sums: np.ndarray
    total_pulls: int = 0


def select_generator_weights(
    strategy: str,
    generator_names: list[str],
    mmd_scores: dict[str, float],
    validation_f1_scores: dict[str, float],
    mopso_config: MopsoConfig,
    seed: int,
    bandit_state: BanditState | None = None,
    temperature: float = 0.05,
    exploration: float = 0.5,
) -> tuple[np.ndarray, MopsoResult | None]:
    """Select global generator weights via MOPSO or simpler comparison strategies.

    Supported strategies:
      - ``mopso``: multi-objective PSO with normalized Tchebycheff selection.
      - ``softmax``: temperature-scaled softmax over validation F1 scores.
      - ``bandit_ucb``: UCB1 upper-confidence weights over cumulative validation F1.
      - ``greedy``: full mass on the single highest validation-F1 generator.
      - ``validation_only``: linear validation-F1 proportional weighting (no MMD/entropy).
    """
    n = len(generator_names)
    if n == 0:
        return np.empty(0, dtype=np.float64), None

    if strategy == "mopso":
        res = optimize_generator_weights(
            generator_names, mmd_scores, validation_f1_scores, mopso_config, seed=seed
        )
        return res.weights, res

    f1_vec = np.asarray(
        [validation_f1_scores.get(name, 0.0) / 100.0 for name in generator_names],
        dtype=np.float64,
    )

    if strategy == "softmax":
        temp = max(temperature, 1e-6)
        shifted = (f1_vec - f1_vec.max()) / temp
        probs = np.exp(shifted)
        probs = probs / max(probs.sum(), 1e-12)
        return _normalize_simplex(probs, lower_bound=mopso_config.weight_lower_bound), None

    if strategy == "greedy":
        weights = np.full(n, mopso_config.weight_lower_bound, dtype=np.float64)
        best_idx = int(np.argmax(f1_vec))
        weights[best_idx] = 1.0 - (n - 1) * mopso_config.weight_lower_bound
        return _normalize_simplex(weights, lower_bound=mopso_config.weight_lower_bound), None

    if strategy == "validation_only":
        # Weight solely by validation F1 above the worst generator (no MMD, no entropy).
        excess = np.maximum(f1_vec - f1_vec.min(), 0.0)
        if excess.sum() <= 1e-12:
            weights = np.ones(n, dtype=np.float64) / n
        else:
            weights = excess / excess.sum()
        return _normalize_simplex(weights, lower_bound=mopso_config.weight_lower_bound), None

    if strategy == "bandit_ucb":
        if bandit_state is None:
            bandit_state = BanditState(
                counts=np.zeros(n, dtype=np.float64),
                reward_sums=np.zeros(n, dtype=np.float64),
                total_pulls=0,
            )
        bandit_state.counts += 1.0
        bandit_state.reward_sums += f1_vec
        bandit_state.total_pulls += n
        means = bandit_state.reward_sums / np.maximum(bandit_state.counts, 1.0)
        bonus = exploration * np.sqrt(
            np.log(max(bandit_state.total_pulls, 2)) / np.maximum(bandit_state.counts, 1.0)
        )
        ucb = means + bonus
        temp = max(temperature, 1e-6)
        shifted = (ucb - ucb.max()) / temp
        probs = np.exp(shifted)
        probs = probs / max(probs.sum(), 1e-12)
        return _normalize_simplex(probs, lower_bound=mopso_config.weight_lower_bound), None

    raise ValueError(f"Unknown weighting strategy: {strategy}")
