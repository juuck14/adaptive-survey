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
    p.add_argument('--prior-gaussian',type=Path,help='Optional Gaussian prior JSON')
    p.add_argument('--gaussian-test-responses',type=Path,help='Optional fixed Gaussian response bank')
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--particles',type=int,default=1024)
    p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args()
    for rep in range(1,11):
        sample=args.samples_dir/f'sampled_respondents_rep{rep:02d}.csv'
        if not sample.is_file():raise FileNotFoundError(f'Missing sample: {sample}')
    environments=[('mnl',args.prior_mnl,args.test_responses),
                  ('panel_mmnl',args.prior_mmnl,args.test_responses)]
    if bool(args.prior_gaussian)!=bool(args.gaussian_test_responses):
        p.error('--prior-gaussian and --gaussian-test-responses must be supplied together')
    if args.prior_gaussian:
        environments.append(('gaussian_mixture',args.prior_gaussian,args.gaussian_test_responses))
    for generator,prior,response_bank in environments:
        if not prior.is_file():raise FileNotFoundError(f'Missing fitted prior: {prior}')
        for rep in range(1,11):
            cmd=[sys.executable,str(Path(__file__).with_name('run_synthetic_bayesian.py')),
                 '--sample',str(args.samples_dir/f'sampled_respondents_rep{rep:02d}.csv'),
                 '--test-responses',str(response_bank),
                 '--split-manifest',str(args.split_manifest),
                 '--prior',str(prior),'--generator',generator,
                 '--output-dir',str(args.output_dir),'--particles',str(args.particles),
                 '--seed',str(args.seed)]
            print(f'\n=== {generator} rep{rep:02d} ===',flush=True)
            subprocess.run(cmd,check=True)
    print(f'All {10*len(environments)} Bayesian runs completed and validated for their supported schema.',flush=True)

if __name__=='__main__':main()
