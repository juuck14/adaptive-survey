# Inputs for the paired simulation

Run `python reproduce.py prepare` from the repository root to regenerate the potential choices offline. The [simulation code](../../course/simulation.py) checks the reconstructed bank before training or collection.

| Input | Purpose |
|---|---|
| `streams_01.csv` through `streams_20.csv` | One ordinal index and profile stratum per synthetic person, with integer seeds for MNL choices, Panel MMNL choices, panel tastes and Bayesian particles |
| `learners.csv` | Ordered indices for training (1,200) and validation (300) |
| `assignments_01.csv` through `assignments_10.csv` | Ten paired rosters with 500 assignments per context, a Non-graph tie-breaking seed and a GNN ordering key |
| `weights.csv` | Aggregate weights for the 20 profile strata used in the sampling quotas |
| `panel_calibration.csv` | Pre-survey population means for 30 identifiable terms and five random-effect standard deviations |
| [mnl_truth.csv](../fixed_mnl/mnl_truth.csv) | Pre-survey population means for the 30 identifiable MNL terms |

The [original design manifest](../../configs/team_20261112/package_manifest.json) defines the profile indicators. The three sample prefixes TRA, LAY and STO select transfer, layover and stopover. The 15,000 evaluation assignments use 14,407 unique indices. A profile that appears in several rounds retains its potential choices. Training and validation are disjoint from this union.

The [exporter](../../course/export_design.py) preserves the original integer random streams before replacing the synthetic identifiers with ordered indices. Read seeds as integers. Converting these values to floating point loses precision. The full study uses the same seed 2026 and evaluation schedules as the original design. The included data contain no original UUIDs, individual answers, fitted parameters or policy outputs.
