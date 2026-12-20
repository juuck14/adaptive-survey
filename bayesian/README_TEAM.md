# Bayesian adaptive design

The course runner uses expected information gain to choose six questions after three fixed initial tasks. It fits an empirical prior separately for each response environment on 1,200 training profiles with 54 tasks per person. Acquisition uses 512 particles and only the revealed responses.

From the root of a prepared repository, run a small MNL pilot.

```bash
python reproduce.py pilot --method bayesian --generator mnl
```

See the [reproduction guide](../docs/reproduction.md) for original inputs, full collection and recovery. The [implementation notes](code/README.md) describe earlier development experiments. The main comparison uses synthetic priors. Fitted priors and individual survey outputs are generated locally.
