> **Original development notes.** For the final two environments and the actual input layout, use [the course runner](../../docs/reproduction.md). Raw data and fitted models are external.

**2026-11-21 UPDATE:** This README documents the older Stage-6 human-prior workflow. For the current synthetic-only group experiment and executable Stage-7 scripts, see [the course runner](../../docs/reproduction.md).

---

# Bayesian Adaptive Design — Independent Choice Model, Posterior, EIG & Human-Only Fit

## Purpose

This is the **independent likelihood and SP feature-encoding layer** for the Bayesian adaptive baseline in DS535. It does **not** load or copy any fitted MNL/MMNL parameters, prior variances, or latent tastes from the response generator. The same human survey *variable definitions and coding conventions* are retained to describe the same choice tasks, not to reproduce its fitted model.

The module constructs a 4 × 34 fixed feature matrix `X` for A/B/C/NONE, plus a configurable 4 × d matrix `Z` for whichever individual random effects are selected **later using human training data**. `NONE_ASC` is available as a separately specified random intercept of the opt-out alternative.

The `fixed_beta` vector is an input. It is deliberately **not estimated** in this stage. This stage also does not implement a prior, posterior update, acquisition rule, train/validation/test split, or performance evaluation.

## Folder placement

Place this `Bayesian_Adaptive_Design` folder in the same parent folder as `Nemotron_Generator_Integration`, whose `outputs/sp_tasks.json` supplies the **existing 54 SP tasks** for extended validation. The real-task test is optional; the example test can run independently.

## Run on Mac

```bash
cd "bayesian"
source ~/nemotron-venv/bin/activate
python test_choice_model.py
```

Expected output when sibling task data is present:

```text
PASS: all 54 real tasks, 18 per context
PASS: independent survey features, stable choice probabilities, random-effect interface
NOTE: no fitting, posterior inference, or EIG is implemented in this stage
```

## Key functions

- `task_context(task)`: blocks 1–2 = transfer, 3–4 = layover, 5–6 = stopover
- `build_fixed_matrix(task, person)`: encode actual task and demographics into X
- `build_random_matrix(task, person, random_names)`: create configurable random-effect columns Z
- `choice_probabilities(task, person, fixed_beta, random_names=(), random_delta=None)`: calculate softmax probability of A/B/C/NONE
- `log_choice_probability(...)`: compute observed-choice log likelihood

## Modelling decisions not yet fixed

1. Human respondent-level train/validation/test split (teamwide, no held-out leakage)
2. Selection of individual random effects based on human training data, not generator selection
3. Estimation of population mean effects and covariance; posterior approximation
4. Acquisition (candidate: expected information gain) and common evaluation rules

**Synthetic MNL/MMNL response columns** are used **only as observation sources** in future simulations. Their generator coefficients or latent true tastes are not inputs to this model.

---

## Stage 2 — Individual particle posterior (added)

Stage 2 adds `particle_posterior.py` and `test_particle_posterior.py`. Stage 1 `choice_model.py` remains unchanged.

- Initialize `ParticlePosterior.from_gaussian(mean, covariance, n_particles=1024, seed=...)` with an **externally specified prior**. Test priors are invented; the model does not load the response generator's fitted coefficients or random-effect variances.
- `posterior.observe(task, person, fixed_beta, random_names, observed_choice)` updates the particle weights using only the **one choice revealed at this step** and returns its pre-update predictive probability.
- `posterior.predictive_probabilities(task, person, fixed_beta, random_names)` returns the posterior-predictive four-alternative probabilities.
- `posterior.mean`, `.weights`, `.effective_sample_size`, and `.n_observed` provide posterior diagnostics.
- Each respondent must have their **own posterior object**; never carry a test respondent's observed answers into another respondent or into global fitting.
- No automatic resampling/rejuvenation is implemented yet. Monitor ESS and assess particle count for stability before final experiments.

### Mac smoke tests

```bash
cd "bayesian"
source ~/nemotron-venv/bin/activate
python test_choice_model.py
python test_particle_posterior.py
```

Expected Stage 2 test output:

```text
PASS: exact sequential Bayes updates and normalized weights
PASS: Gaussian prior simulation, 1,024 particles, stable seed
PASS: observed SP choice shifts individual preference posterior
PASS: NONE alternative posterior update and predictive probabilities
NOTE: toy prior only; no human fitting, acquisition, or evaluation implemented
```

### Next steps

1. Choose random feature names and estimate fixed coefficients/population prior from the **human training split** (not the response generator).
2. Implement EIG and fix the team's shared held-out rules before comparisons.
3. Test posterior calibration, particle degeneracy (ESS), and performance under MNL/MMNL synthetic choice realizations.

---

## Stage 3 — Expected Information Gain (EIG) acquisition

Stage 3 adds `acquisition.py`, `test_acquisition.py`, and `demo_eig.py`. The Stage 1/2 implementation is unchanged.

**EIG (in nats)**: `H(posterior predictive choice) - posterior mean of conditional choice entropy`. This is mutual information between the respondent's unknown personal preference vector and their potential choice. It is **not** the predictive entropy alone. EIG is evaluated *before* a question is asked, without accessing its actual choice.

Functions:

- `expected_information_gain(posterior, task, person, fixed_beta, random_names)`: scalar EIG for a single candidate task, computed from current weighted particles; does **not** update the posterior.
- `rank_candidates(..., asked_task_ids=(), heldout_task_ids=(), context=None)`: descending `(task_id, eig)` scores; filters previously asked/held-out questions and can restrict to the 18 tasks in a chosen context. Context labels come from each **task's block**, not from persona traits. Raises on duplicate task IDs.
- `select_next_task(...)`: `(task_id, eig)` for the best eligible task. Exact ties break by `task_id`. Raises when none remain.
- `posterior.observe(...)` from Stage 2: the *only* operation that incorporates a newly revealed response.

No outcome CSV, Response Generator parameters, or private answers are accessed in acquisition. **Human-fitted fixed coefficients, choice of individual random features, population prior, and common holdout/initial-question protocol are not implemented or finalized.** Existing demonstration settings (`fixed_beta=0`, toy prior, selected demo random names, fake answers) are **not** valid final study settings. Final numerical accuracy and EIG rankings must be rechecked after human fitting; monitor particle ESS.

### Mac tests

```bash
cd "bayesian"
source ~/nemotron-venv/bin/activate
python test_choice_model.py
python test_particle_posterior.py
python test_acquisition.py
```

An optional toy 3-question demo uses the **real question attributes**, but **invented preferences and answers**; it is *not an evaluation*:

```bash
python demo_eig.py --context transfer --budget 3
```

Requires sibling `Nemotron_Generator_Integration/outputs/sp_tasks.json`. The test can run without that sibling but skips the real 54-task check. The fixed initial question and common heldout evaluation split must later be supplied by the team evaluation pipeline (do not treat test holdout `B1_Q8/B1_Q9` as a team decision).

---

## Stage 4 — Human-only population fitting (independent of generator parameters)

This stage introduces `human_sp_data.py`, `population_fit.py`, `fit_human_prior.py`,
`load_population_prior.py`, and their tests. Stage 1–3 files remain unchanged.

**What is fitted:** 34 fixed coefficients (survey feature coding), and a
**diagonal Gaussian population prior on prespecified individual deviation
coefficients**, using the **human SP training respondents only**. We use
simulated maximum marginal likelihood (common random Monte Carlo draws) and
weak Gaussian shrinkage. This is an **empirical Bayes mixed-logit approximation**,
not full hierarchical Bayesian inference over population hyperparameters.
It does not read fitted MNL/MMNL coefficients, random scales, or hidden tastes
from `Response_Generator_Handoff`.

**What is NOT decided:** the final respondent-level train/val/test split,
random-effect feature selection, prior sensitivity, optimization settings,
initial task/holdout policy, or downstream performance. The Stage 4 default
random feature `NONE_ASC` is a **provisional code smoke-test example**, not
chosen through validation and not the five random effects from the generator.

### Input / source location

Uses the **original human** survey Excel:

`../Nemotron_Generator_Integration/data/1. all_blocks.xlsx`

The workbook is read one row at a time with Python standard-library XML/ZIP
utilities (not loaded all at once). It is not included in the Stage 4 ZIP.
The source has 621 respondent IDs, 5,589 four-alternative choices, and 54
unique block/CSET question definitions. Each respondent's `ID` plus `CSET`
form one choice situation; exactly one of A/B/C/NONE is selected. This code
reads `GEN_Z`, `GEND_F`, `GEND_PNO`, `EDU_*` from the original sheet; it is not
using Nemotron personas for training. `GEND_O` is absent and set to 0.

### Mac commands

Activate the existing environment and install the new SciPy dependency if needed:

```bash
cd "bayesian"
source ~/nemotron-venv/bin/activate
python -m pip install -r requirements.txt
python test_human_fit.py
python fit_human_prior.py --demo
python test_human_prior_integration.py
```

`--demo` uses a **reproducible, stratified 6-person-per-block subset** of human
respondents. The output `outputs/demo_human_prior.json` is tagged
`demonstration_only: true` and MUST NOT be treated as a fitted study baseline.
It records fixed coefficients, random prior mean/covariance, selected random
feature names, optimization convergence, training ID hash and numerical
configuration. No respondent-level training data is embedded in the file.

Once the team fixes the *shared* training respondent ID list, this command
can fit a human-training-only model. Example (not a command to run now):

```bash
python fit_human_prior.py \
  --train-ids ../common_splits/human_train_ids.txt \
  --random-features NONE_ASC,WIFI_H \
  --draws 128 --maxiter 300 \
  --output outputs/human_prior_train.json
```

The above feature names and integration settings are placeholders pending
human-validation selection. The script explicitly requires either `--demo`
or `--train-ids` so a full-human training run cannot happen accidentally.
A model fitted on all 621 people must not later be used to make an allegedly
out-of-sample *human* held-out comparison.

### Fitting cautions

- Conditional on each possible human taste vector, choices have MNL likelihood.
  Marginal (panel) likelihood integrates the taste distribution across all 9
  answers of a respondent. Optimizer gradients are checked numerically.
- Monte Carlo log likelihood is approximate and its precision depends on the
  random-effect dimensions and draw count. Assess convergence, seed and draw
  sensitivity, and human validation performance before final use.
- Small data and many correlated interaction terms can lead to unstable fixed
  coefficients; retain regularization, check identifiability and covariance.
- `load_human_fitted_prior()` rejects demo outputs by default; only tests can
  explicitly pass `allow_demo=True`. Stage 2 `ParticlePosterior` and Stage 3
  EIG now accept the fitted prior as inputs, but are not yet wired to the
  team's actual comparison/evaluation pipeline.
- Before a final study, establish a **common respondent split** with the
  Fixed / Non-graph / GNN team and select hyperparameters and random-feature
  names using training/validation **without touching held-out human test**.


---

## Stage 5 — Training-only random-effect candidate exploration

This stage **does not decide which random effects are best**. It adds:

- `random_effect_diagnostics.py`: checks whether survey-feature values differ
  among the four alternatives of a question, using only supplied HUMAN training
  IDs. Columns with no within-question variation cannot identify a preference
  effect for that question. Variation alone **does not demonstrate** that the
  coefficient varies between respondents.
- `screen_random_effects.py`: prints diagnostics for `NONE_ASC` and 13 original
  SP attributes; uses no generator coefficient estimates.
- `explore_random_effects.py`: tests small empirical-Bayes specifications, each
  with the NONE intercept plus **one** added random attribute. The exploratory
  defaults (`DNS_B`, `ENG_B`, `ENV_2`) cover distinct survey attribute groups;
  they are **not** the generator's selected random-effects list or approved
  final Bayesian coefficients. This command reports optimization status,
  random-effect standard deviations and IN-SAMPLE simulated marginal log
  likelihood. Training likelihood is **not** a valid model-selection criterion.
- `test_random_effect_diagnostics.py`: basic diagnostics checks on the original
  human survey's design matrix.

### Test and exploration on a small human subset

```bash
python test_random_effect_diagnostics.py
python screen_random_effects.py --demo
python explore_random_effects.py --demo \
  --output outputs/random_effect_exploration_demo.csv
```

Do **not** use these demo outcomes to claim evidence that any random effect
is important or that one candidate model is superior. High-dimensional mixed
logit estimates can be sensitive to the integration draw count, optimizer
initialization, shrinkage and collinearity.

### After the common team split is agreed

Use **only train IDs** for these diagnostics and exploratory fits:

```bash
python screen_random_effects.py --train-ids ../common_splits/human_train_ids.txt
python explore_random_effects.py \
  --train-ids ../common_splits/human_train_ids.txt \
  --candidates DNS_B,MSA_P,WIFI_H,PERF_A,ENG_B,ENV_2,CTSA_A \
  --draws 128 --maxiter 300 \
  --output outputs/random_effect_exploration_train.csv
```

Only after those estimates converge should **separate respondent-held-out
validation data** be used to choose the random-effect specification. Fix the
selection before the human test set is accessed. Later, assess predictive
log-loss at the team's agreed question budgets and common held-out tasks.

All Stage 5 commands are parameter-screening or exploratory-fitting utilities:
they do not modify `choice_model.py`, `particle_posterior.py` or `acquisition.py`.

---

## Stage 6 — Joint random-effect model feasibility (NOT model selection)

This adds `explore_joint_random_effects.py` and `test_joint_random_effects.py`.
It tests multiple **human-only** random-coefficient sets *jointly* rather than
adding only one service coefficient at a time. All prior/hyperparameter values
are estimated from the **specified human training respondents**, with no
parameter transfer from the Response Generator. The optimizer fits a
**diagonal-Normal empirical-Bayes** mixed logit; it is NOT a full hierarchical
Bayesian posterior for population hyperparameters.

Provisional specifications used in the default demonstration:

- 1 random effect: `NONE_ASC` only (minimal baseline)
- 4 random effects: `NONE_ASC,DNS_B,ENG_B,ENV_2` (3 service effects)
- 6 random effects: `NONE_ASC,DNS_B,MSA_P,WIFI_B,ENG_B,ENV_2` (5 service effects)

These are **engineering smoke-test configurations only**. They were chosen to
cover different feature groups, not by analyzing validation outcomes, and they
are NOT claimed to be preferable to any other coefficients or to match the
generator specification. In particular, random-effect identification and
numerical Monte Carlo accuracy can be poor at the demonstration sample size.

Run from the `Bayesian_Adaptive_Design` folder:

```bash
python test_joint_random_effects.py
python explore_joint_random_effects.py --demo \
  --draws 32 --maxiter 100 \
  --output outputs/joint_random_effects_demo.csv
```

For a faster smoke test, you may add `--demo-per-block 2 --draws 8 --maxiter 12`,
but this **will not establish convergence**. To explore custom sets:

```bash
python explore_joint_random_effects.py --demo \
  --models 'NONE_ASC;NONE_ASC,DNS_B,WIFI_H;NONE_ASC,DNS_B,WIFI_H,ENG_B,ENV_2' \
  --draws 64 --seeds 2026,2027 \
  --output outputs/joint_custom_demo.csv
```

The CSV includes optimizer status, training-only simulated log likelihood,
random-effect standard deviations, and simple *design* rank/correlation checks.
It warns if fitted standard deviations approach optimization boundaries or if
within-task design columns are rank-deficient/highly correlated. **A full-rank
feature design does NOT establish that heterogeneity is identifiable.**

For team-common human training IDs, use `--train-ids` and a separate output.
Before making any winner claim, agree with the team on common train/validation/
test respondent splits, common holdout tasks, and evaluated question budgets.
Fit specifications using only training respondents and choose between them
with **validation held-out predictive log loss after equal adaptive questions**.
In-sample simulated marginal likelihood is never a stand-in for this criterion.
Integration draws and multiple seeds should be increased for research runs.

The existing Stage 1–5 scripts remain available and unchanged. The XLSX source
is located in the sibling `Nemotron_Generator_Integration/data` directory; the
source Excel is not bundled in this ZIP.
