"""Check the QRC tester package on this computer.

python check.py              file hashes, the paper tables, and one evaluation of every model and baseline
python check.py --each 5     five evaluations of every model and baseline
python check.py --full       all 14,642 evaluations
python check.py --train      also train one model again and compare its weights

Results go to the folder "results". README.md explains them.
"""

import os

SCORING_THREADS = '1'       # the published scores were made with one thread
TRAINING_THREADS = '10'     # PyTorch's default on the computer that trained the models
THREAD_SETTINGS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
for name in THREAD_SETTINGS:
    os.environ[name] = SCORING_THREADS      # must be set before NumPy and PyTorch are loaded

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import csv
import hashlib
import importlib.metadata
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
QSTUDY = ROOT / 'qstudy'
RESULTS = ROOT / 'results'
CLOSE = 0.5                 # percentage points of lock; see README.md
TRAINED = ('s15__FTB_50000', 200)
VERSIONS = ('numpy', 'scipy', 'torch', 'stable-baselines3', 'gymnasium')


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    result = hashlib.sha256()
    with open(path, 'rb') as stream:
        while block := stream.read(1 << 20):
            result.update(block)
    return result.hexdigest()


def content_hash(arrays):
    """Hash every array of one evaluation: names, types, shapes and values."""
    import numpy as np
    result = hashlib.sha256()
    for key in sorted(arrays):
        value = np.asarray(arrays[key])
        if value.dtype.kind == 'f':
            value = np.where(np.isnan(value), np.nan, value) + 0.0      # one form of NaN and of zero
        result.update(f'{key}|{value.dtype.str}|{value.shape}|'.encode())
        result.update(value.tobytes())
    return result.hexdigest()


def check_versions():
    wanted = dict(line.strip().split('==') for line in open(ROOT / 'requirements.txt', encoding='utf-8') if '==' in line)
    found = {name: importlib.metadata.version(name) for name in VERSIONS}
    wrong = [f'{name} {found[name]} (published results: {wanted[name]})' for name in VERSIONS if found[name] != wanted[name]]
    if sys.version_info[:2] != (3, 10):
        wrong.append(f'Python {sys.version.split()[0]} (published results: 3.10.19)')
    return not wrong, 'same as published' if not wrong else 'DIFFERENT: ' + ', '.join(wrong)


def check_files():
    rows = read_csv(ROOT / 'MANIFEST.csv')
    bad = [row['path'] for row in rows if not (ROOT / row['path']).is_file() or sha256(ROOT / row['path']) != row['sha256']]
    return not bad, f'{len(rows) - len(bad)} of {len(rows)} match MANIFEST.csv' + ''.join(f'\n    missing or changed: {path}' for path in bad[:20])


def same_table(new, published):
    """Return 'identical', 'equal' (numbers within one part in a billion) or 'different'."""
    if new.read_bytes() == published.read_bytes():
        return 'identical'
    a, b = read_csv(new), read_csv(published)
    if len(a) != len(b) or any(list(x) != list(y) for x, y in zip(a, b)):
        return 'different'

    def equal(x, y):
        if x == y:
            return True
        try:
            x, y = float(x), float(y)
        except ValueError:
            return False
        return abs(x - y) <= 1e-9 * max(1, abs(y))
    # Long text cells hold lists such as "101:0.77;102:0.78".
    pieces = lambda cell: cell.replace(':', ';').split(';')
    good = all(len(pieces(x[k])) == len(pieces(y[k])) and all(map(equal, pieces(x[k]), pieces(y[k]))) for x, y in zip(a, b) for k in x)
    return 'equal' if good else 'different'


def check_tables():
    folder = RESULTS / 'tables'
    folder.mkdir(parents=True, exist_ok=True)
    run = subprocess.run([sys.executable, '-B', str(ROOT / 'analysis' / 'tools' / 'paper_tables.py')], capture_output=True, text=True)
    if run.returncode:
        return False, 'the table script failed:\n' + run.stderr[-1500:]
    found = {path.stem: same_table(folder / path.name, path) for path in sorted((ROOT / 'tables').glob('*.csv'))}
    wrong = [name for name, result in found.items() if result == 'different']
    count = list(found.values()).count
    return not wrong, f"{count('identical')} identical, {count('equal')} equal to 9 digits, {len(wrong)} different" + ''.join(f'\n    different: {name}' for name in wrong)


def command(row, out):
    """Arguments for qstudy/evaluate.py that repeat one published evaluation."""
    method = row['method']
    if method.startswith('rl:'):
        method = 'rl:' + (QSTUDY / method[3:]).as_posix()
    return ['--method', method, '--cfg', (QSTUDY / row['config']).as_posix(), '--cond', row['condition'], '--split', 'sealed',
            '--episodes', row['episodes'], '--seed_base', row['seed_base'], '--out', str(out)]


def score(row):
    """Repeat one evaluation and compare every stored value."""
    import numpy as np
    import torch
    torch.set_num_threads(int(SCORING_THREADS))
    if str(QSTUDY) not in sys.path:
        sys.path.insert(0, str(QSTUDY))
    import evaluate
    start = time.time()
    with np.load(ROOT / 'scores' / row['scores_file']) as stored:
        published = stored[f"{row['episodes']}__lock_w1000"][int(row['scores_row'])]
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / 'evaluation.json'
        sys.argv = ['evaluate.py', *command(row, out)]
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            code = evaluate.main()
        if code:
            raise RuntimeError(f"{row['evaluation']}: evaluate.py stopped with code {code}\n{log.getvalue()}")
        with np.load(out.with_suffix('.npz')) as archive:
            new = {key: archive[key] for key in archive.files}
    difference = 100 * float(new['lock_w1000'].mean() - published.mean())
    status = 'identical' if content_hash(new) == row['content_sha256'] else 'close' if abs(difference) <= CLOSE else 'different'
    return dict(evaluation=row['evaluation'], status=status, published_lock_percent=100 * float(published.mean()),
                measured_lock_percent=100 * float(new['lock_w1000'].mean()), difference_points=difference, seconds=round(time.time() - start, 1))


def choose(rows, each):
    """Pick evaluations of every model and baseline in a fixed order that does not depend on the results."""
    groups = {}
    for row in rows:
        groups.setdefault((row['method'], row['probe']), []).append(row)
    order = lambda row: (int(row['episodes']) > 300, hashlib.sha256(row['evaluation'].encode()).hexdigest())
    return [row for group in groups.values() for row in sorted(group, key=order)[:each]]


def check_scores(each, jobs):
    rows = read_csv(ROOT / 'evaluations.csv')
    rows = rows if each is None else choose(rows, each)
    done, failed, start = [], [], time.time()
    with ProcessPoolExecutor(jobs) as pool:
        futures = {pool.submit(score, row): row['evaluation'] for row in rows}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                done.append(future.result())
            except (Exception, SystemExit) as error:
                failed.append(f'{futures[future]}: {error!r}')
            if n % max(1, len(rows) // 10) == 0:
                print(f'    {n} of {len(rows)} evaluations after {(time.time() - start) / 60:.1f} min', flush=True)
    if done:
        write_csv(RESULTS / 'evaluations.csv', sorted(done, key=lambda row: row['evaluation']))
    count = [row['status'] for row in done].count
    differences = [row['difference_points'] for row in done] or [0]
    largest, average = max(map(abs, differences)), sum(differences) / len(differences)
    text = f"{count('identical')} of {len(rows)} identical, {count('close')} close, {count('different')} different, {len(failed)} failed; lock difference at most {largest:.3f} points, {average:+.3f} on average"
    return not failed and not count('different'), text + ''.join(f'\n    {line}' for line in failed[:10])


def check_training():
    import torch
    name, seed = TRAINED
    out = RESULTS / 'training' / f'{name}_seed_{seed}'
    shutil.rmtree(out, ignore_errors=True)
    environment = {**os.environ, **{name: TRAINING_THREADS for name in THREAD_SETTINGS}, 'PYTHONDONTWRITEBYTECODE': '1'}
    run = subprocess.run([sys.executable, '-B', 'train_ppo.py', '--config', f'configs/frozen/{name}.json', '--seed', str(seed), '--out', str(out)],
                         cwd=QSTUDY, env=environment, capture_output=True, text=True)
    if run.returncode:
        return False, 'training failed:\n' + run.stderr[-1500:]
    weights = [torch.load(io.BytesIO(zipfile.ZipFile(folder / 'best_model.zip').read('policy.pth')), map_location='cpu')
               for folder in (QSTUDY / 'runs' / name / f'seed_{seed}', out)]
    same = sum(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])
    return same == len(weights[0]), f'{name}, seed {seed}: {same} of {len(weights[0])} weight arrays identical'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--each', type=int, default=1, metavar='N', help='evaluations to repeat for every model and baseline (default 1)')
    size.add_argument('--full', action='store_true', help='repeat all 14,642 evaluations')
    parser.add_argument('--train', action='store_true', help='also train one model again')
    parser.add_argument('--jobs', type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)), help='evaluations to run at the same time (default %(default)s)')
    options = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    checks = [('Software versions', check_versions), ('Package files', check_files), ('Paper tables', check_tables),
              ('Model scores', lambda: check_scores(None if options.full else options.each, options.jobs))]
    if options.train:
        checks.append(('Training', check_training))
    lines, passed = [], True
    for title, check in checks:
        print(f'{title} ...', flush=True)
        good, text = check()
        passed &= good
        lines.append(f"{'PASS ' if good else 'CHECK'}  {title}: {text}")
        print(lines[-1], flush=True)
    lines.append('All checks passed.' if passed else 'Some checks need attention. README.md explains the results.')
    (RESULTS / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n' + lines[-1])
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
