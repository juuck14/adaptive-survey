"""Run the slide-protocol GNN with a frozen source snapshot and durable log."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / 'code/outputs/slide-protocol-20261124'
OUTPUT = ROOT / 'code/outputs/gnn2-slide-n1200-v300-n500-rep10-single-20261124'
LOG = OUTPUT.with_suffix('.log')
if OUTPUT.exists() or LOG.exists():
    raise FileExistsError('Use a fresh study directory and log')

def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

sources = set((ROOT / 'code').glob('*.py'))
for subdir in ('nongraph/adaptive-survey-main/src/adaptive_survey',
               'Bayesian_Adaptive_Design/Bayesian_Adaptive_Design'):
    sources.update((ROOT / subdir).glob('*.py'))
sources.add(ROOT / 'docs/Response Generator/response_generator.py')
snapshot = CONTROL / 'source_snapshot'
snapshot.mkdir(exist_ok=False)
hashes = {}
for path in sorted(sources):
    relative = path.relative_to(ROOT)
    target = snapshot / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    hashes[str(relative)] = sha(path)
write(CONTROL / 'source_snapshot_sha256.json', hashes)

command = [sys.executable, '-u', 'code/main.py', '--slide-study',
           '--learner-split', str(CONTROL / 'pretraining_split.json'),
           '--output', str(OUTPUT)]
env = dict(os.environ)
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    env[key] = '2'
started_wall, started_perf = time.time(), time.perf_counter()
with LOG.open('w', encoding='utf-8') as log:
    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
    write(CONTROL / 'active_run.json', {'pid': child.pid, 'command': command,
          'started_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
          'output': str(OUTPUT), 'log': str(LOG)})
    print(f'Started slide-protocol GNN, PID {child.pid}; log: {LOG}', flush=True)
    for line in child.stdout:
        log.write(line)
        log.flush()
        print(line, end='', flush=True)
    code = child.wait()
wall, perf = time.time() - started_wall, time.perf_counter() - started_perf
write(CONTROL / 'runtime.json', {'exit_code': code, 'wall_seconds': wall,
      'perf_counter_seconds': perf, 'ended_at_utc': datetime.now(timezone.utc).isoformat()})
active = json.loads((CONTROL / 'active_run.json').read_text())
active.update(status='completed' if code == 0 else 'failed', exit_code=code)
write(CONTROL / 'active_run.json', active)
print(f'Study process exited {code}; elapsed wall={wall:.1f}s / perf={perf:.1f}s', flush=True)
sys.exit(code)
