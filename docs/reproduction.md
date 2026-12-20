# Reproducing the airport choice study

## Included experiment

Use `python reproduce.py fixed-mnl` after the [quick installation](../README.md). The command fits a new model for each budget and round and prints one line per budget. It reads the task design and the [grouped inputs](../datasets/fixed_mnl). No original respondent files or team ZIP are needed.

The MNL likelihood adds one log probability per observed choice. For people with identical design features who see the same task, the contribution is the sum of the four log probabilities weighted by the number choosing each alternative. These totals preserve the objective and its gradient. The [grouped estimator](../course/fixed_mnl.py) uses the same feature construction, 30 identifiable terms, MNL objective, scale factors, optimizer and metric definitions as the full experiment.

A Fixed schedule specifies the same questions for everyone in a context, so these counts suffice at each prefix. Adaptive policies depend on the sequence of answers given by one person. Panel MMNL integrates over a person's entire panel. Both need the original linked choices.

## What each run measures

The primary test is recovery of the population parameters. Each simulation assigns 500 synthetic respondents to each of transfer, layover and stopover. The same profiles and potential answers are used by the four policies in a round. There are 10 rounds, with 14,407 unique evaluation respondents across 15,000 assignments. The same person can recur across rounds. The ten rounds condition on the same response bank.

All four policies open with three common questions. Fixed then finishes the nine tasks of block 1, 3 or 5. The adaptive policies choose six more tasks from the other 15 in the assigned context. Bayesian selects by expected information gain under its particle posterior. DeepSets (Non-graph) and the two-hop GNN use the same weighted Jensen–Shannon score, a proxy for predictive dependence. Each method observes a choice only after selecting the question.

Each budget K takes the first K observations of the same trajectory, including the three initial tasks. The common estimator fits MNL or Panel MMNL to the 1,500 panels in each round. We evaluate 30 identifiable means and, separately for Panel MMNL, five random-coefficient standard deviations.

For coefficient j, let e(r,j) be estimate minus generating value in round r.

* **Mean absolute bias** averages the absolute value of each coefficient's mean error across rounds.
* **Pooled RMSE** takes the square root after averaging squared errors over all rounds and coefficients in the group.
* **Minimum budget** is the first K from 3 through 9 with pooled RMSE at most the Fixed K=9 value. The joint panel criterion requires both groups at the same K. An empty minimum means the threshold was never reached. A round-level hit at any K is different from a hit at the pooled minimum.

## Local inputs for the full experiment

The commands below use the original simulation inputs. Keep them in the ignored directory shown here. Do not upload individual responses, identifiers or checkpoints.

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

The local workspace keeps 54 potential answers per selected person for both scenarios. The Fixed/Non-graph index retains only the relevant contexts for evaluation, for a total of 346,842 rows. The Bayesian runner builds a new manifest for these three study cohorts, fits its priors on the 1,200 learners and uses that same manifest for collection. No archived prior, original checkpoint or cached coefficient fit is required.

## Run from the repository root

Use Python 3.11 or 3.12. The commands below use a CPU installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. The default output directory is `outputs/course`. Use `--data PATH` for a different input directory and pass the same `--work PATH` throughout one run.

**Short raw-data check.** These commands collect Fixed responses, fit all ten MNL models at K=9 and compare both summary statistics with a fresh fit on the grouped data. The tolerance is 0.000001.

```bash
python reproduce.py prepare
python reproduce.py fixed-check
```

To rebuild the grouped input CSVs from the prepared response bank and sample assignments, run `python -m course.build_fixed_inputs` after preparation. This writes to the new directory `outputs/rebuilt-mnl`. The builder reads no fitted study estimates.

**Pilot.** After preparation, use small collections to check input and output formats. The two neural methods use one epoch in pilot mode. Bayesian still fits the prior on all training respondents. The pilot is excluded from scoring.

```bash
python reproduce.py pilot --generator mnl
python integration/test_all_context_responses.py
```

**Full experiment.** Start in a fresh work directory. This path is CPU-intensive, especially GNN training and panel likelihood optimization. No GPU is required.

```bash
python reproduce.py all --work outputs/full
```

Alternatively run separate stages with the same work path. Choose either this sequence or the preceding command.

```bash
python reproduce.py prepare --work outputs/staged
python reproduce.py collect --work outputs/staged
python reproduce.py recover --work outputs/staged
```

Collection and recovery accept `--method fixed|bayesian|non_graph|graph` and `--generator mnl|panel_mmnl`. Recovery also accepts `--budget 9` or another integer from 3 to 9. Collection refuses to overwrite a method/scenario directory. Move an incomplete directory aside before repeating it. Estimates are cached by input in the recovery folder. Start a new work directory if you change the estimation code or environment. Pilot output is separate from full runs.

## Files and checks

| Location under the work directory | Contents |
|---|---|
| `prepared/` | Local index, validated design, samples and learner split |
| `study/<method>/<generator>/` | One response CSV per round, plus method-specific model files |
| `recovery/K*/fits/` | Local fits with provenance and convergence records |
| `recovery/all/` | Recomputed curves, nine-question comparison, per-round scores and minimum budgets |

The unified code uses the team's likelihood and optimizer in `evaluation/parameter_recovery_20261121` and sparse likelihood in `evaluation/four_method_sobol4096_20261203`. It regenerates intermediate fits rather than loading the original dated directories. Panel integration progresses from 256 to 2,048 to 4,096 to 8,192 draws. The last step pairs 4,096 scrambled Sobol points with their negatives, using seed 20261203. The rerun records the actual grid hash and warns if it differs from the archived fingerprint. A fresh fit can differ numerically from the saved study estimates.

The GNN collector runs in its own Python process so the original model uses its pinned 38-file source snapshot. Its internal pilot estimator is not used for the common comparison. With the study settings, the neural models use a single model per environment, 1,024 training episodes per epoch, 720 validation episodes, at most nine revealed answers and batch sizes 64 (Non-graph) or 32 (GNN). Bayesian uses 64 integration draws for fitting and 512 particles for acquisition. Its random-effect specification is NONE_ASC for MNL, and NONE_ASC, DNS_B, ENG_B, ENV_2 for Panel MMNL.

The optional `integration/` scripts document profile mapping, original task extraction and response generation. The two pre-processing scripts require the separately licensed parquet and original survey workbook, plus `integration/requirements.txt`. The main study reuses the mapped profiles, 54-task catalog and frozen responses. The integration smoke test reads `outputs/course` by default. Set `SURVEY_WORK` for other paths.

Older scripts retain historical configurations. Use the root entry points for the course comparison. The 300-person development example, the human-prior experiments, Gaussian mixture and optional OpenCL code are outside the final two-environment run.
