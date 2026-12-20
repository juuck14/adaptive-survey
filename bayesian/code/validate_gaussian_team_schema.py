"""Local Gaussian-only extension of the team's Nov-12 strict CSV validator.

Does NOT modify the official team validator. Allows `gaussian_mixture` as a
third generator value; all other cohort, schema, context, quota and task
checks still come from the supplied validator. Team approval of this
additional generator label is required for the final shared estimator.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('responses',type=Path)
    parser.add_argument('--handoff-dir',type=Path,required=True)
    parser.add_argument('--expect-respondents',type=int)
    parser.add_argument('--expect-per-context',type=int)
    args=parser.parse_args(argv)
    source=args.handoff_dir/'validate_and_convert.py'
    spec=importlib.util.spec_from_file_location('original_team_validator',source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load original team validator: {source}')
    validator=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    if validator.GEN!={'mnl','panel_mmnl'}:
        raise ValueError('Team validator changed: inspect version before extending it')
    validator.GEN = set(validator.GEN)|{'gaussian_mixture'}
    fields,rows,catalog,summary=validator.validate(
        args.responses,args.expect_respondents,args.expect_per_context)
    if any(r['generator_type']!='gaussian_mixture' for r in rows):
        raise ValueError('Gaussian extension may validate only Gaussian runs')
    print(json.dumps({'valid':True,'validation_kind':'local_gaussian_extension_NOT_team_approved',
                      'runs':summary,'response_rows':len(rows)},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
