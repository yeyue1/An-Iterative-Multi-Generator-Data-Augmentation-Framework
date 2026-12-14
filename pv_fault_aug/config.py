from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


FAULT_CLASSES = ["NS", "SC", "OC", "PS", "DOA", "DOA+SC", "DOA+OC"]
SUPPORTED_GENERATORS = ("wgan_gp", "ctgan", "cvae", "vaegan", "ddpm", "cddpm")
SUPPORTED_CLASSIFIERS = ("cnn1d", "resnet1d", "bilstm")
SUPPORTED_VARIANTS = (
    "full",
    "baseline",
    "no_feedback",
    "no_difficulty",
    "no_dual_gate",
    "no_convergence",
)
SUPPORTED_STOP_RULES = ("joint", "either")
SUPPORTED_WEIGHTING_STRATEGIES = (
    "mopso",
    "softmax",
    "bandit_ucb",
    "greedy",
    "validation_only",
)
SUPPORTED_SPLIT_MODES = ("stratified", "group_disjoint", "chronological")


@dataclass
class DataConfig:
    data_path: Path | None = None
    label_column: str = "label"
    feature_prefix: str | None = None
    feature_dim: int = 100
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20
    scarce_ratio: float = 0.10
    random_seed: int = 42
    n_runs: int = 5
    class_names: list[str] = field(default_factory=lambda: FAULT_CLASSES.copy())
    metadata_columns: tuple[str, ...] = ()
    irradiance_column: str = "irradiance"
    temperature_column: str = "temperature"
    module_column: str = "module_id"
    condition_column: str = "condition_id"
    session_column: str = "session_id"
    date_column: str = "date"
    split_mode: str = "stratified"
    group_column: str | None = None


@dataclass
class ClassifierConfig:
    architecture: str = "cnn1d"
    epochs: int = 200
    feedback_epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 20
    dropout: float = 0.5


@dataclass
class GeneratorConfig:
    names: tuple[str, ...] = SUPPORTED_GENERATORS
    latent_dim: int = 32
    hidden_dims: tuple[int, ...] = (256, 512, 256)
    # Supplementary Material Table S1: generators are trained for 80 epochs.
    epochs: int = 80
    # The smoke-test switches in the run scripts lower both values.
    quick_epochs: int = 80
    batch_size: int = 128
    learning_rate: float = 2e-4
    beta_vae: float = 4.0
    gradient_penalty: float = 10.0
    critic_steps: int = 5
    diffusion_steps: int = 1000
    diffusion_sample_steps: int = 50

    def training_epochs(self) -> int:
        """Epochs used for a normal run; ``--quick`` lowers both values."""
        return max(1, min(self.epochs, self.quick_epochs))


@dataclass
class FrameworkConfig:
    # Difficulty weights, Eq. (wdiff).
    alpha_error: float = 0.4
    alpha_uncertainty: float = 0.3
    alpha_scarcity: float = 0.3
    # Laplace smoothing constant beta_s in Eq. (smk).
    contribution_smoothing: float = 1.0
    # Gate 1 thresholds.
    mmd_threshold: float = 0.10
    # Wasserstein tolerance is looser than the MMD tolerance because the
    # 1-Wasserstein distance in the normalised wavelet+statistic space grows
    # with the feature dimension faster than the kernel MMD; 0.15 is the value
    # reported in the manuscript (tau_WD) and admits the accepted classes whose
    # realised WD lies in 0.08-0.14 while still rejecting the early-round GAN
    # candidates that sit near 0.2.
    wasserstein_threshold: float = 0.15
    # Gate 2: epsilon_g, rho_g, and epsilon_tol in Eq. (gate2accept).
    min_f1_gain: float = 0.005
    gate_utility_weight: float = 0.7
    macro_f1_degradation_tolerance: float = 0.002
    # R_eval: matched evaluation runs for Gate 2 and the round-level gain.
    gate_eval_runs: int = 3
    # Stopping rule, Eq. (stopjoint).
    max_iterations: int = 30
    stop_f1_saturation: float = 0.005
    stop_f1_deterioration: float = 0.002
    f1_saturation_window: int = 5
    center_drift_threshold: float = 0.01
    stop_rule: str = "joint"
    # Allocation bounds.
    max_per_round_generation_ratio: float = 5.0
    base_quota: int = 32
    min_quota: int = 4
    max_quota: int = 256
    # Generator-weighting strategy.
    weighting_strategy: str = "mopso"
    softmax_temperature: float = 0.05
    bandit_exploration: float = 0.5
    # Ablation switches.
    use_feedback_allocation: bool = True
    use_difficulty_allocation: bool = True
    use_dual_gate: bool = True
    use_convergence_control: bool = True


@dataclass
class MopsoConfig:
    swarm_size: int = 50
    archive_size: int = 50
    iterations: int = 80
    inertia: float = 0.7
    cognitive: float = 1.5
    social: float = 1.5
    weight_lower_bound: float = 1e-8
    # Entropy objective f_3 in Eq. (mopso_entropy); disabled for the
    # sensitivity row "MOPSO without entropy objective".
    use_entropy_objective: bool = True


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    generators: GeneratorConfig = field(default_factory=GeneratorConfig)
    framework: FrameworkConfig = field(default_factory=FrameworkConfig)
    mopso: MopsoConfig = field(default_factory=MopsoConfig)
    output_dir: Path = Path("outputs")
    device: str = "auto"
    scenario: str = "scarce"
    variant: str = "full"

    def apply_variant(self) -> None:
        if self.variant == "baseline":
            self.framework.max_iterations = 0
        elif self.variant == "no_feedback":
            # Class quotas and generator weights are fixed and uniform.
            self.framework.use_feedback_allocation = False
        elif self.variant == "no_difficulty":
            # Feedback still drives generator weighting and screening, but
            # per-class quotas are uniform.
            self.framework.use_difficulty_allocation = False
        elif self.variant == "no_dual_gate":
            self.framework.use_dual_gate = False
        elif self.variant == "no_convergence":
            self.framework.use_convergence_control = False

    def validate(self) -> None:
        split_total = self.data.train_ratio + self.data.val_ratio + self.data.test_ratio
        if abs(split_total - 1.0) > 1e-6:
            raise ValueError(f"Train/val/test ratios must sum to 1.0, got {split_total}")
        alpha_total = (
            self.framework.alpha_error
            + self.framework.alpha_uncertainty
            + self.framework.alpha_scarcity
        )
        if abs(alpha_total - 1.0) > 1e-6:
            raise ValueError(f"Difficulty coefficients must sum to 1.0, got {alpha_total}")
        if self.scenario not in {"balanced", "imbalanced", "scarce"}:
            raise ValueError("scenario must be one of: balanced, imbalanced, scarce")
        if self.variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"variant must be one of: {', '.join(SUPPORTED_VARIANTS)}")
        if self.classifier.architecture not in SUPPORTED_CLASSIFIERS:
            raise ValueError(
                f"classifier.architecture must be one of: {', '.join(SUPPORTED_CLASSIFIERS)}"
            )
        unknown_generators = sorted(set(self.generators.names) - set(SUPPORTED_GENERATORS))
        if unknown_generators:
            raise ValueError(f"Unknown generators: {unknown_generators}")
        if len(self.generators.names) == 0 and self.variant != "baseline":
            raise ValueError("At least one generator is required unless variant is baseline")
        if not 0.0 <= self.framework.gate_utility_weight <= 1.0:
            raise ValueError("gate_utility_weight must be in [0, 1]")
        if self.framework.gate_eval_runs < 1:
            raise ValueError("gate_eval_runs must be at least 1")
        if self.framework.contribution_smoothing <= 0:
            raise ValueError("contribution_smoothing must be positive")
        if self.framework.stop_rule not in SUPPORTED_STOP_RULES:
            raise ValueError(
                f"stop_rule must be one of: {', '.join(SUPPORTED_STOP_RULES)}"
            )
        if self.framework.stop_f1_saturation < 0:
            raise ValueError("stop_f1_saturation must be non-negative")
        if self.framework.stop_f1_deterioration < 0:
            raise ValueError("stop_f1_deterioration must be non-negative")
        if self.framework.f1_saturation_window < 1:
            raise ValueError("f1_saturation_window must be at least 1")
        if self.framework.max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")
        if self.framework.weighting_strategy not in SUPPORTED_WEIGHTING_STRATEGIES:
            raise ValueError(
                "weighting_strategy must be one of: "
                f"{', '.join(SUPPORTED_WEIGHTING_STRATEGIES)}"
            )
        if self.data.split_mode not in SUPPORTED_SPLIT_MODES:
            raise ValueError(
                f"split_mode must be one of: {', '.join(SUPPORTED_SPLIT_MODES)}"
            )
        if self.mopso.archive_size < 1:
            raise ValueError("mopso.archive_size must be at least 1")