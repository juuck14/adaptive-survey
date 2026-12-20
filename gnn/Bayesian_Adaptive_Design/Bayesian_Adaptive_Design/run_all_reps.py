"""Run all 10 replications x two generator environments AFTER fitting priors.

Requires sampled_respondents_rep01.csv through rep10.csv in --samples-dir.
Each run invokes the strict team CSV validator. Aborts on first failure.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples-dir',required=True,type=Path)
    p.add_argument('--test-responses',required=True,type=Path)
    p.add_argument('--split-manifest',required=True,type=Path)
    p.add_argument('--prior-mnl',required=True,type=Path)
    p.add_argument('--prior-mmnl',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--handoff-dir',type=Path,default=Path(__file__).resolve().parent.parent/'Survey_Team_Handoff')
    p.add_argument('--particles',type=int,default=1024)
    p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args()
    for rep in range(1,11):
        sample=args.samples_dir/f'sampled_respondents_rep{rep:02d}.csv'
        if not sample.is_file():raise FileNotFoundError(f'Missing sample: {sample}')
    for generator,prior in [('mnl',args.prior_mnl),('panel_mmnl',args.prior_mmnl)]:
        if not prior.is_file():raise FileNotFoundError(f'Missing fitted prior: {prior}')
        for rep in range(1,11):
            cmd=[sys.executable,str(Path(__file__).with_name('run_synthetic_bayesian.py')),
                 '--sample',str(args.samples_dir/f'sampled_respondents_rep{rep:02d}.csv'),
                 '--test-responses',str(args.test_responses),
                 '--split-manifest',str(args.split_manifest),
                 '--prior',str(prior),'--generator',generator,
                 '--output-dir',str(args.output_dir),'--handoff-dir',str(args.handoff_dir),
                 '--particles',str(args.particles),
                 '--seed',str(args.seed)]
            print(f'\n=== {generator} rep{rep:02d} ===',flush=True)
            subprocess.run(cmd,check=True)
    print('All 20 Bayesian results completed and individually validated.',flush=True)

if __name__=='__main__':main()
