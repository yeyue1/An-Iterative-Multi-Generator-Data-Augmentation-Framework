# Feedback-Guided Multi-Generator Augmentation for Photovoltaic Fault Diagnosis

This repository contains the implementation of the feedback-guided
multi-generator data-augmentation framework described in the manuscript
*Feedback-Guided Multi-Generator Augmentation for Photovoltaic Fault Diagnosis*
(*Solar Energy*). It covers the closed-loop augmentation policy, its
component-level ablation variants, comparison baselines (including equal-sample
and compute-matched random-search and validation-selected ensembles),
leakage-resistant group-disjoint and chronological splits, five-fold
group-disjoint nested cross-validation with variance decomposition, full-class
and per-generator physical realism and memorization diagnostics, and
generator-weighting strategy comparisons.

The field I-V dataset is not included due to commercial confidentiality (see
the manuscript's Data-availability statement). All scripts read a CSV or NPZ
file via `--data-path`, and a small synthetic demo file can be generated for
smoke tests.

## Environment

Python 3.10+ with PyTorch, NumPy, scikit-learn, pandas, and Matplotlib:

```powershell
pip install -r requirements.txt
```

## Dataset format

CSV: a label column (`label` by default) plus one column per I-V point
(`f0` ... `f99`, or any names when `--feature-prefix` is used). Optional
metadata columns (`irradiance`, `temperature`, `module_id`, `session_id`,
`date`, `condition_id`) are excluded from the features and carried through the
split for regime stratification, group-disjoint splitting, chronological
splitting, and nested cross-validation.

NPZ: an array `x` of shape `[n_samples, 100]` and an array `y` with either the
string labels `NS`, `SC`, `OC`, `PS`, `DOA`, `DOA+SC`, `DOA+OC` or integer IDs
`0..6` in that order. Optional metadata arrays use the same column names.

## Experimental protocol

Three real-sample scenarios are constructed before augmentation (Table 2):
`balanced` (160 samples/class), `imbalanced` (all 6710 records), and `scarce`
(about 10% of each class, 671 records). Each scenario is split 60/20/20 into
training, validation, and test subsets with record-level stratification for the
main benchmark, and evaluated under strictly group-disjoint, chronological, and
five-fold group-disjoint nested cross-validation splits for leakage-resistant
robustness assessment.

In the fixed-partition benchmark, **every run and every method uses one shared
partition per scenario**; only model initialization and stochastic training
differ between runs. The shared partition is built from the data seed
(`--partition-seed`, default 42), while run `i` uses model seed
`partition_seed + 100*i`. Validation data drive classifier feedback, Gate 2,
MOPSO objectives, and stopping; the test subset is used only for final
reporting. In nested cross-validation, outer test groups are strictly isolated
from every preprocessing, normalization, augmentation, and selection step.

Unless noted, reported values are the mean and sample standard deviation
(`ddof=1`) over five matched runs, complemented by paired 95% percentile
bootstrap confidence intervals (5000 resamples) and one-way random-effects
variance decomposition across partitions and seeds.

## Paper-to-code map

| Manuscript item | Script | Output |
| --- | --- | --- |
| Table 3 (group metadata summary) | `run_round2_experiments.py --tasks group_summary` | `group_summary.json` |
| Table 4 (overall performance across scenarios) | `run_experiment.py --scenario ...` | `{scenario}_summary.json` |
| Table 5 (per-class F1, scarce) | `run_baselines.py` / `run_analysis.py` | `per_class_summary.csv` |
| Table 6 (comparison with baselines) | `run_baselines.py --scenario all` | `comparison_table.csv`, `paired_vs_proposed.csv` |
| Table 7 (equal-sample & compute-matched baselines) | `run_round2_experiments.py --tasks equal_budget` | `equal_budget.json` |
| Table 8 (classifier generality) | `run_classifier_generality.py` | `classifier_generality.csv` |
| Table 9 (component-level ablation) | `run_experiment.py --variant ...` | `{scenario}_summary.json` |
| Table 10 (sensitivity and stopping rule) | `run_sensitivity.py` | `sensitivity.csv` |
| Table 11 (MOPSO vs. alternative weighting strategies) | `run_round2_experiments.py --tasks weighting_strategies` | `weighting_strategies.json` |
| Table 12 (same-budget generator pool, 500 samples) | `run_generator_pool.py --mode fixed --budget 500` | `pool_fixed_summary.csv` |
| Table 13 (group-disjoint & chronological splits) | `run_round2_experiments.py --tasks leakage_splits` | `leakage_splits.json` |
| Table 14 (nested group-disjoint CV & variance decomposition) | `run_round2_experiments.py --tasks nested_cv` | `nested_cv.json` |
| Table 15 (irradiance/temperature regimes) | `run_analysis.py` | `regimes.csv` |
| Table 16 (measurement perturbations & domain shifts) | `run_analysis.py` | `perturbations.csv`, `group_heldout.csv` |
| Table 17 (7-class physical realism & memorization audit) | `run_round2_experiments.py --tasks physical_realism` | `physical_realism_full.json` |
| Supplementary Table S1 (implementation settings) | `pv_fault_aug/config.py` | `config.json` written by each script |
| Supplementary Table S2 (offline computational cost) | `run_baselines.py --scenario scarce` | `cost_table.csv` |
| Supplementary Table S3 (round-level MOPSO weights) | `run_round2_experiments.py --tasks weighting_strategies` | `weighting_strategies.json` |
| Supplementary Table S4 (natural-mode generator pool) | `run_generator_pool.py --mode natural` | `pool_natural_summary.csv` |
| Supplementary Table S5 (dominant class-pair confusions) | `run_analysis.py` | `class_pairs.csv` |
| Supplementary Table S6 (normal-condition physical I-V means) | `run_analysis.py` | `physical_parameters.csv` |
| Supplementary Table S7 (per-generator physical realism audit) | `run_round2_experiments.py --tasks physical_realism` | `physical_realism_full.json` |
| Fig. 5 (run-level F1 and stopping) | `make_figures.py` | `f1_convergence.png` |
| Fig. 6 (quota distribution, scarce) | `make_figures.py` | `quota_distribution.png` |
| Fig. 7 (confusion matrices) | `run_analysis.py` | `figures/confusion_matrices.png` |
| Fig. 8 (real vs. generated samples) | `run_analysis.py` | `figures/real_vs_generated.png` |

## Main commands

```powershell
# Demo smoke test (synthetic data, not the field data)
python run_experiment.py --data-path demo_data\pv_fault_demo.npz --make-demo-data
python run_experiment.py --data-path demo_data\pv_fault_demo.npz --scenario scarce --generators cvae --runs 1 --quick

# Proposed framework, one scenario (Table 4)
python run_experiment.py --data-path path\to\pv_fault_data.csv --scenario scarce --output-dir outputs\scarce

# Baselines (Table 6, Table S2) and component ablation (Table 9)
python run_baselines.py --data-path path\to\pv_fault_data.csv --scenario all --runs 5
python run_experiment.py --data-path path\to\pv_fault_data.csv --scenario balanced --variant no_feedback
python run_experiment.py --data-path path\to\pv_fault_data.csv --scenario imbalanced --variant no_difficulty
python run_experiment.py --data-path path\to\pv_fault_data.csv --scenario scarce --variant no_dual_gate
python run_experiment.py --data-path path\to\pv_fault_data.csv --scenario scarce --variant no_convergence

# Generator pool: controlled same-budget (Table 12) and natural mode (Table S4)
python run_generator_pool.py --data-path path\to\pv_fault_data.csv --scenario scarce --mode fixed --budget 500
python run_generator_pool.py --data-path path\to\pv_fault_data.csv --scenario scarce --mode natural

# Error analysis, robustness, and normal-condition physical checks (Tables 15-16, S5-S6)
python run_analysis.py --data-path path\to\pv_fault_data.csv --scenario scarce --runs 5

# Classifier generality (Table 8) and sensitivity (Table 10)
python run_classifier_generality.py --data-path path\to\pv_fault_data.csv --scenario scarce
python run_sensitivity.py --data-path path\to\pv_fault_data.csv --scenario scarce

# Figures 5 and 6 from the run directories written by run_experiment.py
python make_figures.py --runs-root outputs --output-dir outputs\figures

# Extended leakage-resistant, nested-CV, compute-matched, weighting & full-class physical audits
# (Tables 3, 7, 11, 13, 14, 17, S3, S7)
python run_round2_experiments.py --data-path path\to\pv_fault_data.csv --scenario scarce --tasks all --runs 5 --outer-folds 5 --output-dir outputs\extended
```

Use `--quick` for a fast syntax and pipeline check before the full run; the
full six-generator loop with the manuscript settings is computationally
expensive, especially the diffusion generators and the `R_eval = 3` Gate-2
evaluations per class and round.

## Ablation variants

`--variant` implements the component-level ablation of Table 9:

- `baseline`: no augmentation (`max_iterations = 0`).
- `no_feedback`: class quotas and generator weights are fixed and uniform;
  MOPSO probing and contribution-score updates are skipped.
- `no_difficulty`: feedback still drives generator weighting and screening, but
  per-class quotas are uniform.
- `no_dual_gate`: Gate 1 and Gate 2 are disabled; the round-level F1-gain
  acceptance criterion of the convergence module is retained, so a round whose
  candidates deteriorate validation F1-macro is discarded.
- `no_convergence`: the loop runs for the full `max_iterations` budget without
  F1-saturation / feature-center stopping.

## Sensitivity options

`run_sensitivity.py` evaluates the eight rows of Table 10: the default
`(0.4, 0.3, 0.3)` difficulty weights, uniform weights, error-only,
scarcity-only, MOPSO without the entropy objective, either-condition stopping,
and joint stopping with `tau_stop = 0.005` and `0.020`. The same switches are
available directly on `run_experiment.py`
(`--alpha-error/--alpha-uncertainty/--alpha-scarcity`, `--stop-rule`,
`--stop-saturation`, `--stop-deterioration`, `--center-drift`,
`--no-entropy-objective`), so any other setting can be run through the main
entry point. The two `tau_stop` rows of Table 10 map to `--center-drift`.

## Outputs

`run_experiment.py` writes one directory per run with the final metrics,
per-class F1, the complete iteration history, the test predictions, and the
accepted synthetic samples. Summary files are written at the scenario level.
The other scripts write the CSV/JSON tables listed above plus `config.json`
recording the resolved configuration of the executed experiment.

## Modules

- `pv_fault_aug/config.py`: complete default hyperparameters matching
  Supplementary Material Table S1.
- `pv_fault_aug/data.py`: CSV/NPZ loading, scenario construction, fixed
  stratified split, strictly group-disjoint and chronological splits, five-fold
  group-disjoint nested CV, and training-set min-max normalization.
- `pv_fault_aug/models/generators.py`: WGAN-GP, CTGAN-style conditional GAN,
  CVAE, VAE-GAN, DDPM, and conditional DDPM.
- `pv_fault_aug/models/classifier.py`: 1D-CNN plus the 1D-ResNet and BiLSTM
  classifiers used in the generality analysis.
- `pv_fault_aug/feedback.py`: per-class error rate, entropy confidence, and
  scarcity.
- `pv_fault_aug/allocation.py`: difficulty weights, probing and operational
  quotas, generator-class ratios.
- `pv_fault_aug/mopso.py`: three-objective MOPSO with normalized Tchebycheff
  archive selection plus softmax, UCB bandit, greedy, and validation-only
  weighting comparators.
- `pv_fault_aug/screening.py`: class-wise MMD/Wasserstein Gate 1 and the paired
  `R_eval` class-bound marginal-gain Gate 2, plus the round-level F1 gain.
- `pv_fault_aug/pipeline.py`: the closed-loop process, exact classifier
  evaluation accounting, and result export.
- `pv_fault_aug/baselines.py`: no augmentation, SMOTE, one-shot generators,
  static ensemble, GAN+SMOTE, uncertainty-guided, curriculum-style, and
  compute-matched random-search and validation-selected ensemble baselines.
- `pv_fault_aug/analysis.py`: confusion/class-pair analysis, regime
  stratification, measurement and domain perturbations, group-held-out splits,
  normal-condition physical I-V parameters, and full-class/per-generator
  distributional, physics-residual, monotonicity, memorization, and failure
  diagnostics.
- `pv_fault_aug/stats.py`: paired differences, percentile bootstrap confidence
  intervals, and one-way random-effects partition vs. initialization variance
  decomposition.
- `pv_fault_aug/figures.py`: run-level convergence, quota allocation,
  confusion-matrix, and three-panel real-versus-generated figures.

## Notes

The generated samples are clipped to the normalized `[0, 1]` I-V grid. Gate 2
and the round-level gain are paired: the `R_eval` baseline and temporary
classifiers share the same seed in each evaluation run. Normal-condition
physical parameters (`Voc`, `Isc`, `Pmp`, fill factor) are computed on the
common reference operating point; pass `--voltage-max` and `--current-max` to
express them in volts, amperes, and watts, otherwise they are reported on the
normalized scale.
