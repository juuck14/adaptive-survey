"""Run the DS.50035 airport choice study from grouped or full simulation inputs."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
METHODS = ["fixed", "non_graph", "bayesian", "graph"]
GENERATORS = ["mnl", "panel_mmnl"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["fixed-mnl", "prepare", "pilot", "collect", "recover", "fixed-check", "all"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--work", type=Path, default=ROOT / "outputs/course")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--generator", choices=GENERATORS)
    parser.add_argument("--budget", type=int, choices=range(3, 10))
    parser.add_argument("--handoff", type=Path, help="Original team ZIP for fixed-check.")
    a = parser.parse_args()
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
    if a.step in ("prepare", "all"):
        from course.prepare import prepare
        prepare(a.data.resolve(), work)
    elif not (work / "prepared/prepared.json").is_file():
        parser.error("Run prepare first with the same --work directory")
    if a.step in ("pilot", "collect", "fixed-check", "all"):
        from course.survey import collect
        for method in methods:
            for generator in generators:
                collect(work, method, generator, pilot=a.step == "pilot")
    if a.step in ("recover", "fixed-check", "all"):
        from course.recovery import recover
        recover(work, methods, generators, budgets, a.handoff)


if __name__ == "__main__":
    main()
