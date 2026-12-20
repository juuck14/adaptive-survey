# Adaptive surveys for airport choice

KAIST DS.50035 / AX.50012 · Recommender System and Graph Machine Learning · Team 3

Can an adaptive survey recover population preferences with fewer questions? We compare a fixed efficient design, Bayesian information gain, a DeepSets predictor (Non-graph) and a graph neural network (GNN). Each policy starts with the same three questions and may ask six more. The four methods use the same synthetic respondents and response bank in each of ten paired simulations.

## Reproduce the Fixed MNL results from this repository

Run the following commands with Python 3.11 or 3.12. The only dependencies for this experiment are NumPy and SciPy. The [input data](datasets/fixed_mnl) are part of the checkout.

```bash
git clone https://github.com/juuck14/adaptive-survey.git
cd adaptive-survey
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0
python reproduce.py fixed-mnl
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

**Compare with the report.** Read the row for K = 9 and compare its mean absolute bias and pooled RMSE with the Fixed baseline for MNL means, rounding to the report's precision. The remaining rows give the Fixed MNL budget curve. To fit only the nine-question comparison, run `python reproduce.py fixed-mnl --budget 9`.

The command selects the first K tasks of the [Fixed schedule](evaluation/survey_team_handoff_20261112/fixed_task_order.csv) for each context and fits a fresh multinomial logit model for each of ten rounds. Each round has 1,500 synthetic respondents. All 70 fits start at zero. Only after fitting does the scorer read the 30 generating values used as the comparison target. No result tables, model checkpoints or external archives are required.

The public dataset contains grouped choices for all 18 candidate tasks per context. This preserves the MNL likelihood for a predetermined schedule. The [reproduction guide](docs/reproduction.md) explains the grouping and the separate requirements for adaptive selection and Panel MMNL.

## Additional checks

- `python verify_sampling.py` replays Non-graph episode sampling at the selected training epochs. It reports respondent and context coverage using the shared training settings and task catalog.
- `python verify_metrics.py --demo` tests the scoring formulas on artificial inputs.

## Full experiment with the original inputs

The [reproduction guide](docs/reproduction.md) covers preparation, all four methods, evaluation and tests. The original simulation bank, individual identifiers, complete generator models and trained checkpoints stay outside the repository. Full retraining requires the team's individual simulation inputs. The training and validation lists can be rebuilt from those inputs.

After installing the full dependencies and placing the original inputs locally, run the following in a fresh work directory.

```bash
python reproduce.py all --work outputs/full
python evaluation/four_method_sobol8192_20261203/plot_budget_comparison.py --source outputs/full/recovery/all --destination outputs/figures
```

The tested Linux environment produced a different Sobol grid checksum from the archived one. Fresh Panel MMNL fits record the checksum and may differ numerically from the archived fits. The Fixed MNL command above uses no integration draws.

### Optional check for team archive holders

To check the original four-method results from saved estimates without retraining, run the following with the local team archive.

```bash
python verify_metrics.py --handoff data/DS50035_Project_Code.zip --output outputs/tables
```

The verifier reads six CSV files, computes signed errors and checks five tables. It never executes code from the archive. Omit `--output` for a read-only check.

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
