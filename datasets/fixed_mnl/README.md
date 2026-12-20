# Grouped synthetic choices for Fixed MNL

These are inputs to the survey experiment. They come from the frozen MNL response bank and ten evaluation samples. All 18 tasks in each context are included, even if a particular Fixed schedule never asks them.

| File | Contents |
|---|---|
| `transfer.csv`, `layover.csv`, `stopover.csv` | Counts choosing A, B, C or NONE for each round, task and stratum |
| `strata.csv` | The nine binary design indicators for each of the 20 strata |
| `mnl_truth.csv` | The 30 identifiable generating values for scoring after estimation |

Each context has 500 assignments per round. For one round and one task, sum the four choice columns across the 20 strata to obtain 500. The three files contain 270,000 potential choices. At a budget of nine, the Fixed schedule uses 135,000 choices across ten separate model fits. A stratum describes a combination of shared features. It cannot identify a response history.

The source bank used seed 2026. The ten evaluation samples used seeds 20261111 through 20261120. All choices are synthetic. Neither respondent identifiers nor individual records are included. The scoring target is the pre-survey MNL calibration restricted to the common estimable terms. No per-round estimates, coefficient errors or final comparison tables are stored here.

From the repository root, run `python reproduce.py fixed-mnl` to fit and score the models. See the [reproduction guide](../../docs/reproduction.md) for rebuilding these files from the original study inputs.
