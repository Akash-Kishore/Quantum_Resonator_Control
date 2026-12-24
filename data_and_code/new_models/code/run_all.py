"""Train and evaluate the 20 models one at a time. Safe to stop and start again."""
import json, os, subprocess, sys, time
from pathlib import Path
import psutil
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from seeds import EARLIER_SEEDS, MODEL_SEEDS, PROBES, ROOT, run_dir

LOG, STOP = ROOT / 'logs' / 'run_all.log', ROOT / 'STOP'
NEED_RAM = 2.2e9     # one training peaks near 0.63 GB; keep about 1.5 GB for the user
THREADS = {v: '1' for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}   # as in the earlier retraining
ENV = {**os.environ, **THREADS, 'PYTHONPATH': str(CODE), 'PYTHONDONTWRITEBYTECODE': '1', 'PAPERFIX_D_LEAN_WORKERS': '1'}
LOW = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW

def say(text):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + text
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f: f.write(line + '\n')

def call(name, args):
    with (ROOT / 'logs' / f'{name}.txt').open('a', encoding='utf-8') as f:
        return subprocess.run([sys.executable, '-B', *map(str, args)], cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT, creationflags=LOW).returncode

def finished(target, budget):
    f = target / 'train_summary.json'
    return f.is_file() and json.loads(f.read_text()).get('actual_steps', 0) >= budget

def main():
    failed, jobs = [], [(p, s) for s in MODEL_SEEDS for p in PROBES]
    say(f'START {len(jobs)} models')
    for n, (probe, seed) in enumerate(jobs, 1):
        cfg, target = ROOT / 'configs' / f'{probe}_advancing_config.json', run_dir(probe, seed)
        budget = json.loads(cfg.read_text())['total_steps']
        for attempt in (1, 2):
            if finished(target, budget): break
            if STOP.exists(): say('STOP file found, pausing'); return 3
            if target.exists():     # a partial run cannot be resumed; keep it and start again with the same seed
                target.rename(target.with_name(f'{target.name}_partial_{int(time.time())}'))
            waited = False
            while psutil.virtual_memory().available < NEED_RAM:
                if not waited: say('waiting for free memory'); waited = True
                time.sleep(20)
            t = time.time(); say(f'TRAIN {n}/20 {probe} {seed} attempt {attempt}')
            code = call(f'train_{probe}_{seed}', [CODE / 'qstudy' / 'train_ppo.py', '--config', cfg, '--seed', seed, '--out', target])
            say(f'  exit {code} after {(time.time() - t) / 60:.1f} min')
        if not finished(target, budget): failed.append((probe, seed)); say(f'FAILED {probe} {seed}'); continue
        if not (ROOT / 'eval' / f'{probe}_s{seed}.npz').exists():
            t = time.time(); code = call(f'eval_{probe}_{seed}', [CODE / 'evaluate_seeds.py', probe, seed])
            say(f'  evaluation exit {code} after {(time.time() - t) / 60:.1f} min')
            if code: failed.append((probe, seed, 'eval'))
    for probe in PROBES:
        for seed in EARLIER_SEEDS:
            if STOP.exists(): say('STOP file found, pausing'); return 3
            if not (ROOT / 'eval' / f'earlier_{probe}_s{seed}.npz').exists():
                code = call('eval_earlier', [CODE / 'evaluate_seeds.py', probe, seed, 'earlier']); say(f'EVAL earlier {probe} {seed} exit {code}')
                if code: failed.append((probe, seed, 'earlier eval'))
    if failed: say(f'FINISHED WITH FAILURES {failed}'); return 1
    code = call('analysis', [CODE / 'analyze_seeds.py']); say(f'ALL DONE, analysis exit {code}')
    return code

if __name__ == '__main__':
    lock = ROOT / 'logs' / 'runner.pid'
    if lock.exists() and psutil.pid_exists(int(lock.read_text())) and 'python' in psutil.Process(int(lock.read_text())).name().lower():
        raise SystemExit('already running')
    lock.write_text(str(os.getpid()))
    try: raise SystemExit(main())
    finally: lock.unlink(missing_ok=True)
