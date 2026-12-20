"""Summarize Stage 7 synthetic VALIDATION scores (not final 10-replicate Test)."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir',type=Path,default=Path('validation_results'))
    args=p.parse_args()
    rows=[]
    for f in sorted(args.results_dir.glob('*/validation_summary.json')):
        obj=json.loads(f.read_text(encoding='utf-8'))
        s=obj['overall']
        rows.append({'model':f.parent.name,'generator':obj['generator'],
                     'random_names':','.join(obj['random_names']),
                     'n_people':obj['validation_people'],
                     'nll_prior':round(s['mean_nll_prior'],6),
                     'nll_after_3':round(s['mean_nll_after_3'],6),
                     'acc_prior':round(s['accuracy_prior'],6),
                     'acc_after_3':round(s['accuracy_after_3'],6),
                     'ess_after_3':round(s['mean_ess_after_3'],2)})
    if not rows:
        print('No validation summaries found; run scripts/run_prior_validation.sh first.')
        return
    fields=list(rows[0])
    out=args.results_dir/'validation_comparison.csv'
    with out.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    for row in rows:
        print(f'{row["model"]}: generator={row["generator"]}, NLL after3={row["nll_after_3"]:.5f}, accuracy after3={row["acc_after_3"]:.4f}')
    print('Comparison saved:',out)
    print('Only compare candidates evaluated under the SAME generator. This is VALIDATION, not final Test.')

if __name__=='__main__':main()
