"""Inspect choice-set variation in HUMAN TRAINING respondents, not heterogeneity.

The default demo is a small balanced subset. Final candidate screening must
use the team-approved human training IDs; not held-out or validation responses.
"""
import argparse
import csv
from pathlib import Path
from choice_model import ATTRIBUTES
from fit_human_prior import demo_ids, read_train_ids
from human_sp_data import DEFAULT_HUMAN_XLSX, load_human_survey
from random_effect_diagnostics import feature_diagnostics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--demo',action='store_true')
    g.add_argument('--train-ids',type=Path)
    p.add_argument('--xlsx',type=Path,default=DEFAULT_HUMAN_XLSX)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--demo-per-block',type=int,default=6)
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args()
    survey=load_human_survey(args.xlsx)
    ids=demo_ids(survey,args.seed,args.demo_per_block) if args.demo else read_train_ids(args.train_ids)
    columns=('NONE_ASC',)+ATTRIBUTES
    ds=feature_diagnostics(survey,ids,columns)
    print(f"Mode: {'DEMO ONLY' if args.demo else 'TRAINING IDs ONLY'} ({len(ids)} human respondents)")
    print(f"{'Feature':<12} {'tasks varied':>12} {'share varied':>13} {'active options':>15}")
    for d in ds:
        print(f'{d.feature:<12} {d.variation_n:>6}/{d.n_tasks:<5} {d.variation_fraction:>13.3f} {d.active_alternative_fraction:>15.3f}')
    print('NOTE: Variation does not establish preference heterogeneity or identify the best random effects.')
    if args.output:
        if args.output.exists():p.error(f'Output exists: {args.output}')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(ds[0].__dataclass_fields__))
            writer.writeheader()
            for d in ds: writer.writerow(d.__dict__)
        print('Saved:',args.output)

if __name__=='__main__':main()
