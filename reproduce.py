"""Run the DS.50035 airport choice study from grouped or full simulation inputs."""
import argparse
import os
from pathlib import Path
import sys

# Avoid nested BLAS thread pools in parallel CPU workers. Neural runners set
# the original one- or two-thread PyTorch settings explicitly.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
METHODS = ["fixed", "non_graph", "bayesian", "graph"]
GENERATORS = ["mnl", "panel_mmnl"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["fixed-mnl", "prepare", "pilot", "collect", "recover", "fixed-check", "all"])
    parser.add_argument("--data", type=Path, help="Use an original private source directory instead of the included design.")
    parser.add_argument("--work", type=Path, default=ROOT / "outputs/course")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--generator", choices=GENERATORS)
    parser.add_argument("--budget", type=int, choices=range(3, 10))
    parser.add_argument("--handoff", type=Path, help="Original team ZIP for fixed-check.")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel CPU workers for collection and recovery")
    parser.add_argument("--prior-python", type=Path,
                        help="Separate Python environment for Bayesian prior optimization only")
    parser.add_argument("--resume", action="store_true", help="Reuse verified collections from the same work directory")
    a = parser.parse_args()
    if a.jobs < 1:
        parser.error("--jobs must be positive")
    if a.prior_python and not a.prior_python.is_file():
        parser.error("The requested prior-fitting Python executable does not exist")
    if a.resume and a.step not in ("all", "collect", "pilot", "fixed-check"):
        parser.error("--resume applies to all, collect, pilot or fixed-check")
    if a.handoff and a.step != "fixed-check":
        parser.error("--handoff applies to fixed-check only")
    if a.step == "fixed-mnl":
        if a.method or a.generator:
            parser.error("fixed-mnl uses only the Fixed policy and MNL environment")
        from course.fixed_mnl import report
        report([a.budget] if a.budget else range(3, 10))
        return
    if a.handoff and not a.handoff.is_file():
        parser.error("Supply --handoff PATH/DS50035_Project_Code.zip for this comparison")
    if a.step not in ("pilot", "collect", "recover") and (a.method or a.generator or a.budget):
        parser.error("Method and generator filters apply to pilot, collect or recover only.")
    if a.budget and a.step != "recover":
        parser.error("--budget applies to fixed-mnl and recover")
    work = a.work.resolve()
    methods = [a.method] if a.method else METHODS
    generators = [a.generator] if a.generator else GENERATORS
    budgets = [a.budget] if a.budget else list(range(3, 10))
    if a.step == "fixed-check":
        methods, generators, budgets = ["fixed"], ["mnl"], [9]
    prepared = work / "prepared/prepared.json"
    if a.step in ("prepare", "all") and not (a.resume and prepared.exists()):
        if a.data:
            from course.prepare import prepare
            prepare(a.data.resolve(), work)
        else:
            from course.simulation import prepare
            prepare(work)
    elif not (work / "prepared/prepared.json").is_file():
        parser.error("Run prepare first with the same --work directory")
    if a.step in ("pilot", "collect", "fixed-check", "all"):
        from course.parallel import run_units
        from course.survey import collect_unit
        # Keep the virtual environment's interpreter symlink intact.
        prior_python = a.prior_python.absolute() if a.prior_python else sys.executable
        units = [(work, method, generator, a.step == "pilot", a.resume, prior_python)
                 for method in methods for generator in generators]
        for status in run_units(collect_unit, units, min(a.jobs, len(units))):
            print(status, flush=True)
    if a.step in ("recover", "fixed-check", "all"):
        from course.recovery import recover
        recover(work, methods, generators, budgets, a.handoff, jobs=a.jobs)


if __name__ == "__main__":
    main()
