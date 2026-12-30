"""Stochastic imitation on fixed teams. Run from examples/aei_population."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import gzip
from io import StringIO
import json
from pathlib import Path
import platform

import numpy as np

from handoff import Design, POLICIES, evaluate, replay, sample_scores

TEAM = 16
SEED = 20261230
RUNS = 128
WINDOW = 100
SCENARIOS = (
    Design('baseline'),
    Design('accurate', fp=.0001),
    Design('perfect', fp=0, fn=0),
    Design('noisy', fp=.01),
    Design('cheap_error', penalty=1.),
    Design('expensive_error', penalty=20.),
    Design('low_delay', weights=(.85, .05, .05, .05)),
    Design('late_receipts', weights=(.1, .05, .8, .05)),
    Design('neutral', beta=0),
    Design('isolated', mix=0),
    Design('mostly_J', start=(8, 1, 1)),
    Design('rare_J', start=(2, 19, 19)),
    Design('larger', groups=60),
    Design('panel_feedback', sampled=True),
    Design('accurate_panel', fp=.0001, sampled=True),
    Design('sticky_alarm', sticky=True),
    Design('near_tie', fp=.00035),
    Design('closed', redraw=0),
    Design('accurate_closed', fp=.0001, redraw=0),
    Design('neutral_closed', beta=0, redraw=0),
)
EXTEND = {'baseline', 'accurate', 'closed', 'accurate_closed', 'neutral_closed',
          'panel_feedback', 'accurate_panel', 'sticky_alarm', 'late_receipts', 'neutral'}


def peers(rng, n, runs, mix):
    """Uniform among teammates other than self or among all non-teammates."""
    i = np.arange(n)
    local = (i // TEAM) * TEAM + (i + rng.integers(1, TEAM, (runs, n))) % TEAM
    other = (i // TEAM * TEAM + rng.integers(TEAM, n, (runs, n))) % n
    return np.where(rng.random((runs, n)) < mix, other, local)


def initial(rng, n, runs, start):
    k = np.array(start) * n
    if np.any(k % sum(start)):
        raise ValueError('Starting ratios must allow integer counts')
    a = np.repeat(np.arange(3, dtype=np.int8), k // sum(start))
    return rng.permuted(np.tile(a, (runs, 1)), axis=1)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    mid = p + z*z/(2*n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return max(0., (mid-half)/(1+z*z/n)), min(1., (mid+half)/(1+z*z/n))


def summarize(d, t, p, rows):
    out = dict(scenario=d.name, horizon=t, policy=p, runs=len(rows))
    for key in ('micro', 'new_adopters', 'meso', 'macro_share', 'end_share',
                'switch_rate', 'min_share', 'group_sd'):
        x = np.array([row[key] for row in rows])
        out[key] = x.mean()
        out[key+'_se'] = x.std(ddof=1) / np.sqrt(len(x))
    for key in ('dominant', 'unanimous', 'ever_unanimous'):
        k = sum(row[key] for row in rows)
        out[key] = k
        out[key+'_lo'], out[key+'_hi'] = wilson(k, len(rows))
    hits = [r['first_unanimous'] for r in rows if r['ever_unanimous']]
    out['median_hit_if_hit'] = np.median(hits) if hits else ''
    return out


def simulate(d, runs=RUNS, checkpoints=(250, 1000), window=WINDOW, seed=SEED):
    if not (runs >= 2 and d.groups >= 2 and 0 < window <= min(checkpoints)):
        raise ValueError('Invalid population or window')
    if d.sampled and d.weights != (.25,)*4:
        raise ValueError('Panel feedback requires equal profile weights')
    n = d.groups * TEAM
    means, laws = evaluate(replay(), d)
    scores = means[:, -1]
    # Every comparison uses the same group's assessment of both policies.
    adoption = 1 / (1 + np.exp(-d.beta * (scores[None, :] - scores[:, None])))
    rng, sensor = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    a = initial(rng, n, runs, d.start)
    start = a.copy()
    r = np.arange(runs)[:, None]
    group = np.arange(n) // TEAM
    first = np.full((runs, 3), -1, dtype=int)
    tail = np.empty((window, runs, n), dtype=np.int8)
    changes = np.zeros((window, runs), dtype=int)
    aggregate, raw, curve = [], [], []
    for t in range(max(checkpoints)+1):
        if t:
            b = a[r, peers(rng, n, runs, d.mix)]
            if d.sampled:
                feedback = sample_scores(laws, sensor, (runs, d.groups))
                gap = feedback[r, group, b] - feedback[r, group, a]
                prob = 1 / (1 + np.exp(-d.beta * gap))
            else:
                prob = adoption[a, b]
            # Redraw even in the zero-exploration control to align random streams.
            x = np.where(rng.random(a.shape) < prob, b, a)
            a_next = np.where(rng.random(a.shape) < d.redraw,
                              rng.integers(3, size=a.shape, dtype=np.int8), x)
            tail[(t-1) % window] = a_next
            changes[(t-1) % window] = np.count_nonzero(a != a_next, axis=1)
            a = a_next
        fixed = (a == a[:, :1]).all(axis=1)
        hit = fixed & (first[r[:, 0], a[:, 0]] == -1)
        first[hit, a[hit, 0]] = t
        if t % 10 == 0 or t in checkpoints:
            for k, p in enumerate(POLICIES):
                shares = (a == k).mean(axis=1)
                q10, q90 = np.quantile(shares, [.1, .9])
                curve.append(dict(scenario=d.name, round=t, policy=p, mean=shares.mean(),
                                  q10=q10, q90=q90, any_unanimity=(first[:, k]>=0).mean()))
        if t not in checkpoints:
            continue
        for k, p in enumerate(POLICIES):
            same = (tail == k).all(axis=0)
            counts = (tail == k).reshape(window, runs, d.groups, TEAM).sum(axis=-1)
            totals = counts.sum(axis=2)
            metrics = dict(
                micro=same.mean(axis=1),
                new_adopters=(same & (start != k)).sum(axis=1)/(start != k).sum(axis=1),
                meso=(counts.min(axis=0) >= 13).mean(axis=1),
                macro_share=totals.mean(axis=0)/n,
                end_share=(a == k).mean(axis=1),
                min_share=totals.min(axis=0)/n,
                group_sd=(counts.mean(axis=0)/TEAM).std(axis=1),
                switch_rate=changes.mean(axis=0)/n,
                dominant=(10 * totals.min(axis=0) >= 9*n).astype(int),
                unanimous=(totals.min(axis=0) == n).astype(int),
                ever_unanimous=(first[:, k] >= 0).astype(int),
                first_unanimous=first[:, k],
            )
            rows = [dict(scenario=d.name, horizon=t, policy=p, replicate=i,
                         **{name: values[i] for name, values in metrics.items()})
                    for i in range(runs)]
            raw.extend(rows)
            aggregate.append(summarize(d, t, p, rows))
    policy_rows = [dict(scenario=d.name, policy=p, completion=m[0],
                        premature=m[1], abort=1-m[0]-m[1], hold_s=m[2], reward=m[3])
                   for p, m in zip(POLICIES, means)]
    return policy_rows, aggregate, raw, curve


def scenario(d):
    horizons = (250, 1000, 4000) if d.name in EXTEND else (250, 1000)
    return simulate(d, checkpoints=horizons)


def write_csv(path, rows):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f'{v:.10g}' if isinstance(v, float) else v for k, v in row.items()})
    data = buf.getvalue().encode()
    if path.suffix == '.gz':
        data = gzip.compress(data, compresslevel=9, mtime=0)
    path.write_bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--out', type=Path, default=Path('results'))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(python=platform.python_version(), numpy=np.__version__, seed=SEED,
                    runs=RUNS, window=WINDOW, team_size=TEAM, extend=sorted(EXTEND),
                    scenarios=[asdict(d) for d in SCENARIOS])
    (args.out / 'design.json').write_text(json.dumps(manifest, indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(scenario, SCENARIOS))
    names = ['payoffs.csv', 'summary.csv', 'replicates.csv.gz', 'paths.csv.gz']
    for name, entries in zip(names, zip(*results)):
        write_csv(args.out / name, [row for table in entries for row in table])
    print(f'{len(SCENARIOS)} scenarios x {RUNS} replicates written to {args.out}')


if __name__ == '__main__':
    main()
