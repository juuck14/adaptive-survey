# Adaptive surveys for airport choice

KAIST DS.50035 / AX.50012 · Recommender System and Graph Machine Learning · Team 3

Can an adaptive survey recover population preferences with fewer questions? We compare a fixed efficient design, Bayesian information gain, a DeepSets predictor (Non-graph) and a graph neural network (GNN). Each policy starts with the same three questions and may ask six more. The four methods use the same synthetic respondents and response bank in each of ten paired simulations.

## Reproduce sampling coverage with no external data

Use Python 3.11 or 3.12. After cloning the repository, install NumPy and replay the Non-graph sampler.

```bash
git clone https://github.com/juuck14/adaptive-survey.git
cd adaptive-survey
python -m pip install "numpy>=1.26,<3"
python verify_sampling.py
```

This check uses the [study design](configs/team_20261112) and the selected epochs in the [seed-2026 training log](docs/SEED2026_RERUN_20261202.json). Survey answers do not affect sampling, so integer positions are sufficient to replay the random draws.

| Environment | Selected epoch | Training respondents seen | Respondent–context pairs seen |
|---|---:|---:|---:|
| MNL | 27 | 1,200 | 3,599 of 3,600 |
| Panel MMNL | 116 | 1,200 | 3,600 of 3,600 |

The validation sample contains 298 distinct respondents across 720 episodes (240 transfer, 227 layover and 253 stopover). This check reproduces sample coverage conditional on the selected epochs. Model fitting and recovery use the separate inputs below.

## Recompute the four-method comparison

The metric checker uses only the Python standard library. Run from the repository root.

```bash
python verify_metrics.py --demo
```

The self-test checks the arithmetic on artificial inputs. To reproduce the course results, put the original team archive in the ignored `data/` directory. Request the study archive from the project team if you do not have a copy. The verifier reads six CSVs locally and never executes code from the archive.

```bash
python verify_metrics.py --handoff data/DS50035_Project_Code.zip --output outputs/tables
```

The command computes 18,200 signed coefficient errors. It checks the bias and pooled RMSE at each budget, the per-round RMSEs, the nine-question comparison, and the pooled and per-round minimum budgets. Expect five `PASS` lines for 84, 840, 12, 12 and 120 rows, followed by the nine-question RMSEs. Omit `--output` for a read-only run. Each export needs a new directory.

## Regenerate figures

After computing the tables, install the plotting dependencies and run the figure script.

```bash
python -m pip install "matplotlib>=3.8,<4" "numpy>=1.26,<3"
python evaluation/four_method_sobol8192_20261203/plot_budget_comparison.py --source outputs/tables --destination outputs/figures
```

## Refit from the original survey inputs

The [reproduction guide](docs/reproduction.md) covers installation, the exact local input layout, checksums, pilot runs and complete re-estimation. The raw response bank, original generator parameters and respondent identifiers stay outside Git. Contact the project team for access to the original simulation inputs. The training and validation lists can be rebuilt from those inputs.

After setting up the environment and inputs, run a short check from the repository root.

```bash
python -m pytest -q
python reproduce.py prepare
python reproduce.py fixed-check --handoff data/DS50035_Project_Code.zip
```

The last command collects the Fixed responses and re-estimates the MNL parameters at nine questions for all ten simulations. For all four methods and both environments, use `python reproduce.py all --work outputs/full` in a fresh directory. A full rerun trains new models and can take substantially longer. Fresh panel fits record their Sobol grid checksum. The tested Linux environment produced a different checksum from the archived grid, so use the metric check above for the original comparison.

## Source map

| Directory | Role |
|---|---|
| [course](course) | Common input preparation, collection and estimation |
| [integration](integration) | Profile mapping, task extraction and response generation |
| [src/adaptive_survey](src/adaptive_survey) | Fixed and Non-graph training, acquisition and rollout |
| [bayesian/code](bayesian/code) | Prior fitting, particle updates and expected information gain |
| [gnn/code](gnn/code) | Graph construction, message passing and question selection |
| [evaluation](evaluation) | Shared estimators, diagnostics, budget analysis and plots |
| [tests](tests) | Data checks, policy tests, graph masking and numerical consistency |

The GNN uses its original source snapshot in a separate process. The [earlier CLI guide](docs/legacy_cli.md) documents the standalone development experiments. Use the root commands above for the four-method study.
