# Adaptive surveys for airport choice

KAIST DS.50035 / AX.50012 · Recommender System and Graph Machine Learning · Team 3

Can an adaptive survey recover population preferences with fewer questions? We compare a fixed efficient design, Bayesian information gain, a DeepSets predictor (Non-graph) and a graph neural network (GNN). Each policy starts with the same three questions and may ask six more. The four methods use the same synthetic respondents and response bank in each of ten paired simulations.

## Reproduce the full study

Use **Python 3.12 on Linux**. The checkout includes the [simulation design](datasets/simulation), task catalog, population calibrations, learner split and all ten evaluation samples. Once dependencies are installed, the run is offline. It needs no external data download, saved model or table of estimates.

```bash
git clone https://github.com/juuck14/adaptive-survey.git
cd adaptive-survey
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python reproduce.py all --jobs 4 --resume
```

The last command regenerates and verifies 1,717,956 potential choices, trains the predictors, fits the Bayesian priors, runs all four surveys and estimates the parameters for each prefix. The full run has 560 fits across two environments, ten rounds, four policies and seven budgets (K = 3–9). Allow several hours or more on CPU. Use `--jobs 1` for lower memory use. Repeat the same command after an interruption to reuse completed collections and fits. Use a fresh `--work` path if the code, inputs or environment change.

### Compare with the report

Open the following files under `outputs/course/recovery/all/` after the full run. All generated responses, models and results stay local.

| File | What to check |
|---|---|
| `comparison_9_questions.csv` | Mean absolute coefficient bias and pooled RMSE at K = 9 for each method and parameter group |
| `budget_curves.csv` | Both metrics at each budget from 3 to 9 |
| `minimum_pooled.csv` | First budget meeting the Fixed K = 9 RMSE benchmark, including the joint panel criterion |
| `per_run_rmse.csv`, `minimum_per_run.csv` | The corresponding round-level comparisons |

Compare at the precision used in the report. Panel MMNL uses 8,192 integration draws. The tested Linux environment produced a different Sobol grid checksum from the original run. Floating-point differences can also affect when Bayesian prior fitting stops and which subsequent questions are selected. The [reproduction guide](docs/reproduction.md) describes the estimators, diagnostics and individual stages.

To draw the budget comparison after estimation, run

```bash
python evaluation/four_method_sobol8192_20261203/plot_budget_comparison.py --source outputs/course/recovery/all --destination outputs/figures
```

### Quick check

Run this command from the repository root with NumPy and SciPy installed.

```bash
python reproduce.py fixed-mnl
```

The command fits the Fixed MNL models from [grouped synthetic inputs](datasets/fixed_mnl) at each question budget from 3 to 9. Each budget uses ten simulation replications with 1,500 synthetic respondents per replication.

#### Reproducibility verification

The **K = 9** line corresponds to the **Fixed** column in the **MNL coefficients** row of Table 2 in the final report. The reproduced values below come from a fresh checkout of [`a3c3888`](https://github.com/juuck14/adaptive-survey/commit/a3c3888ccd76903f6f10d9a59fea266d806886d6) on Linux with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

| Metric (K = 9) | Reported in Table 2 | Reproduced |
|---|---:|---:|
| Mean absolute bias | 0.01690 | 0.016898691 |
| Pooled RMSE | 0.07590 | 0.075904605 |

Both metrics match Table 2 when rounded to five decimal places. A separate fit using regenerated individual responses produced the same values to nine decimal places. To repeat that check, run the [Fixed check](docs/reproduction.md#checks-before-the-full-run).

Run `python -m pytest -q` for the test suite.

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
