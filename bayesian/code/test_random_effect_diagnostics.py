"""Simple deterministic tests for the feature-screening diagnostic."""
from dataclasses import dataclass
import numpy as np
from choice_model import ATTRIBUTES
from human_sp_data import load_human_survey
from random_effect_diagnostics import feature_diagnostics

s=load_human_survey()
ids=s.respondent_ids[:6]
r=feature_diagnostics(s,ids,('NONE_ASC','DNS_B','ENG_B','ENV_2'))
assert r[0].feature=='NONE_ASC'
assert r[0].n_tasks==54 and r[0].variation_n==54
assert abs(r[0].active_alternative_fraction-0.25)<1e-14
assert all(0<=d.variation_fraction<=1 for d in r)
assert all(0<=d.active_alternative_fraction<=1 for d in r)
try:
    feature_diagnostics(s,ids,['DNS_B','DNS_B'])
except ValueError: pass
else:raise AssertionError('duplicate features not rejected')
try:
    feature_diagnostics(s,['nonexistent'],['NONE_ASC'])
except ValueError: pass
else:raise AssertionError('invalid IDs not rejected')
# Different attributes must not be treated as the same column; sufficient test
# that real survey coding exists and at least one candidate varies within sets.
assert any(d.variation_n>0 for d in r[1:])
print('PASS: human SP design variability calculations and candidate validation')
print('PASS: NONE_ASC variation on every question, no generator parameters needed')
print('NOTE: feature screen is not a heterogeneity test or validation-based model selection')
