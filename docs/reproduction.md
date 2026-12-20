# Reproducing the airport choice study

## Study inputs

Follow the [installation and run instructions](../README.md) from the repository root. The tested CPU environment uses Python 3.12, PyTorch 2.15.0, NumPy 2.3.5 and SciPy 1.17.0. The default command is `python reproduce.py all --jobs 4 --resume`.

The [simulation design](../datasets/simulation) stores the random streams, stratum assignments, training and validation order, round rosters and the population parameters used to simulate choices. The data preparation stage gives each synthetic profile a local ID, draws one taste vector per panel and recreates both choices for all 54 tasks per profile. It verifies the entire bank against a fingerprint of the original synthetic inputs before fitting. Each method uses the same 1,200 training, 300 validation and 14,407 distinct evaluation profiles where applicable. The Fixed and Non-graph index covers the relevant contexts in 346,842 rows.

The two sets of generating values have two uses, simulating responses and scoring estimates. The policies and the optimizer do not receive these targets. The four interactions with constant zero columns are excluded from recovery. The simulator asserts that those columns are zero.

## What each run measures

The primary test is recovery of the population parameters. Each simulation assigns 500 synthetic respondents to each of transfer, layover and stopover. The same profiles and potential answers are used by the four policies in a round. There are 10 rounds, with 14,407 unique evaluation respondents across 15,000 assignments. The same person can recur across rounds. The ten rounds condition on the same response bank.

All four policies open with three common questions. Fixed then finishes the nine tasks of block 1, 3 or 5. The adaptive policies choose six more tasks from the other 15 in the assigned context. Bayesian selects by expected information gain under its particle posterior. DeepSets (Non-graph) and the two-hop GNN use the same weighted Jensen–Shannon score, a proxy for predictive dependence. Each method observes a choice only after selecting the question.

Each budget K takes the first K observations of the same trajectory, including the three initial tasks. The common estimator fits MNL or Panel MMNL to the 1,500 panels in each round. We evaluate 30 identifiable means and, separately for Panel MMNL, five random-coefficient standard deviations.

For coefficient j, let e(r,j) be estimate minus generating value in round r.

* **Mean absolute bias** averages the absolute value of each coefficient's mean error across rounds.
* **Pooled RMSE** takes the square root after averaging squared errors over all rounds and coefficients in the group.
* **Minimum budget** is the first K from 3 through 9 with pooled RMSE at most the Fixed K=9 value. The joint panel criterion requires both groups at the same K. An empty minimum means the threshold was never reached. A round-level hit at any K is different from a hit at the pooled minimum.

## Run in stages

After installation, either run the single full command in the README or run these three commands with the same work directory.

```bash
python reproduce.py prepare --work outputs/staged
python reproduce.py collect --work outputs/staged --jobs 4 --resume
python reproduce.py recover --work outputs/staged --jobs 4
```

The default path without `--work` is `outputs/course`. Preparation needs a new directory. If preparation is interrupted before the study index is ready, use a new path. During collection, `--resume` checks the preparation metadata and every completed response CSV against saved digests. A collection is one method in one environment, including its training and ten rounds. An incomplete collection is preserved under a name ending in `.interrupted-<id>` and retried. Recovery caches each completed fit. Use one writer per work directory and a new path after changing the inputs, code or numerical environment.

To restrict collection or recovery, pass `--method fixed|bayesian|non_graph|graph` and/or `--generator mnl|panel_mmnl`. Recovery also accepts a single `--budget` from 3 through 9. A filtered recovery writes a separate subdirectory with the chosen settings. The complete set of tables is built when all 560 fits are available.

### Checks before the full run

```bash
python reproduce.py prepare --work outputs/check
python reproduce.py fixed-check --work outputs/check --jobs 2 --resume
python reproduce.py pilot --work outputs/check --method graph --jobs 2 --resume
python -m pytest -q
```

The Fixed check collects the ten MNL rounds, fits K = 9 and checks both summary metrics against an independent grouped fit to within 0.000001. The pilot uses six respondents per environment and a single training epoch for neural methods. The Bayesian pilot still fits a prior on the full training cohort. Pilot data are never scored. Use `python verify_metrics.py --demo` to check aggregation with an artificial fixture.

The [grouped estimator](../course/fixed_mnl.py) uses the same feature construction, 30 identifiable terms, MNL objective, scale factors, optimizer and metric definitions as the full run. For people with identical design features who see the same task, the log likelihood is the sum of the four log probabilities weighted by the choice counts. The [grouped counts](../datasets/fixed_mnl) preserve the objective and gradient for a fixed schedule. Adaptive policies and the panel likelihood use the regenerated individual histories. To regenerate the grouped inputs too, run `python -m course.build_fixed_inputs --work outputs/check`. This writes to a new directory, `outputs/rebuilt-mnl`.

## Files and checks

| Location under the work directory | Contents |
|---|---|
| `prepared/` | Local index, validated design, samples and learner split |
| `study/<method>/<generator>/` | One response CSV per round, plus method-specific model files |
| `recovery/K*/fits/` | Local fits with provenance and convergence records |
| `recovery/all/` | Recomputed curves, nine-question comparison, per-round scores and minimum budgets |
| `recovery/all/coefficient_estimates.csv`, `coefficient_errors.csv` | Per-round parameters and signed errors for the full comparison |

The unified code uses the team's likelihood and optimizer in `evaluation/parameter_recovery_20261121` and sparse likelihood in `evaluation/four_method_sobol4096_20261203`. It regenerates all intermediate fits locally. Panel integration progresses from 256 to 2,048 to 4,096 to 8,192 draws. The last step pairs 4,096 scrambled Sobol points with their negatives, using seed 20261203. The rerun records the actual grid hash and warns if it differs from the archived fingerprint. The Bayesian panel prior also reached the optimizer stopping criterion at a different iteration on the tested Linux environment. This can affect subsequent adaptive choices. Compare the recalculated metrics with the report and allow for these numerical differences.

The GNN collector runs in its own Python process so the original model uses its pinned 38-file source snapshot. Its internal pilot estimator is not used for the common comparison. With the study settings, the neural models use a single model per environment, 1,024 training episodes per epoch, 720 validation episodes, at most nine revealed answers and batch sizes 64 (Non-graph) or 32 (GNN). Bayesian uses 64 integration draws for fitting and 512 particles for acquisition. Its random-effect specification is NONE_ASC for MNL, and NONE_ASC, DNS_B, ENG_B, ENV_2 for Panel MMNL.

### Optional separate environment for prior fitting

The default command uses the same Python environment throughout. To check a different optimizer installation, pass `--prior-python` to `all`, `collect` or `pilot` with the path to an interpreter containing NumPy and SciPy. Only the Bayesian prior fitting subprocess uses it. Collection, neural training and parameter recovery retain the primary environment. Start a new work directory when comparing environments.

```bash
python reproduce.py all --jobs 4 --resume --work outputs/alternate --prior-python /path/to/prior-env/bin/python
```

This option is for sensitivity checks. The exact dependency versions for the original Bayesian fit were not recorded in the supplied prior metadata. Changing numerical libraries can shift the L-BFGS-B stopping point, even with identical input arrays and particle seeds.

## Optional source audit

The public run starts at the selected synthetic study population. For an independent audit from the original team files, use `python reproduce.py prepare --data data --work outputs/audit` with the following local inputs.

```text
data/
  Nemotron_Split_80_10_10.zip
  Response_Generator_Handoff.zip
  nemotron_mapped.csv
  samples/
    human_joint_distribution_607.csv
    reserved_respondent_uuids.csv
    sampling_manifest_10rep.json
    sampled_respondents_rep01.csv ... sampled_respondents_rep10.csv
```

Keep both ZIPs intact. The sample CSVs and manifest are from For Adaptive Survey / Synthetic Respondents. The mapped population is from Nemotron_Generator_Integration / outputs. Keep original encodings, row order and line endings. Checksums are in [configs/input_sha256.json](../configs/input_sha256.json) and the sampling manifest.

The preparation command rebuilds both ordered UUID lists by applying the GNN's seed-2026 ranking to supported profiles after excluding the union of evaluation UUIDs. Both lists must match the original file digests, including byte order mark and CRLF. If supplied, data/train_uuids.csv and data/validation_uuids.csv are checked as well. The 80/10/10 archive is storage for the response bank. **Read all three partitions** before applying the final 1,200/300 learner split. Reusing the storage partition labels would select the wrong people.

To export the design from that original preparation, run `python -m course.export_design --work outputs/audit`. This writes to a new directory under `outputs/`. The original UUIDs are used only locally.

The `integration/` scripts document the initial profile mapping and task extraction. Those upstream preprocessing steps need the original licensed parquet and survey workbook, plus `integration/requirements.txt`. The included design already contains the selected profiles by stratum and the 54 tasks are in `bayesian/sp_tasks.json`.

Older scripts retain historical configurations. Use the root entry points for the course comparison. The 300-person development example, human-prior experiments, Gaussian mixture and optional OpenCL code are outside the final two-environment run.
