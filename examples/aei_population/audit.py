"""Check the archived summary against replicate data and print the crossover."""
import csv
from collections import defaultdict
import gzip
from pathlib import Path

import numpy as np

from handoff import Design, POLICIES, evaluate, replay
from simulate import EXTEND, RUNS, SCENARIOS

root = Path(__file__).resolve().parent / 'results'
keys = {(d.name, str(t), p) for d in SCENARIOS for p in POLICIES
        for t in ((250, 1000, 4000) if d.name in EXTEND else (250, 1000))}


def key(row):
    return row['scenario'], row['horizon'], row['policy']


def require(test, label):
    if not test:
        raise ValueError(label)


with (root/'summary.csv').open() as f:
    summaries = list(csv.DictReader(f))
require(len(summaries) == len(keys) and set(map(key, summaries)) == keys, 'incomplete summary')
bands = defaultdict(list)
totals = defaultdict(float)
with gzip.open(root/'replicates.csv.gz', 'rt') as f:
    for row in csv.DictReader(f):
        bands[key(row)].append(row)
        totals[row['scenario'], row['horizon'], row['replicate']] += float(row['macro_share'])
        require(float(row['micro']) <= float(row['min_share']) <= float(row['macro_share']),
                f'window bounds {key(row)}')
        require(int(row['dominant']) == (float(row['min_share']) >= .9), 'dominance flag')
        require(int(row['unanimous']) == (float(row['min_share']) == 1), 'unanimity flag')
require(set(bands) == keys and all(abs(x-1) < 1e-8 for x in totals.values()), 'policy shares')
for row in summaries:
    records = bands[key(row)]
    require(len(records) == RUNS and {int(r['replicate']) for r in records} == set(range(RUNS)),
            f'replicate count {key(row)}')
    for metric in ('macro_share', 'micro', 'meso', 'new_adopters', 'min_share',
                   'end_share', 'switch_rate', 'group_sd'):
        x = [float(r[metric]) for r in records]
        require(abs(np.mean(x)-float(row[metric])) < 1e-8, metric)
        require(abs(np.std(x, ddof=1)/np.sqrt(RUNS)-float(row[metric+'_se'])) < 1e-8, metric)
    for metric in ('dominant', 'unanimous', 'ever_unanimous'):
        require(sum(int(r[metric]) for r in records) == int(row[metric]), metric)

print(f'Checked {len(summaries)} summary rows against {len(summaries)*RUNS} replicate rows.')
traces = replay()


def gap(fp):
    scores = evaluate(traces, Design('crossing', fp=fp))[0][:, -1]
    return scores[0]-scores[2]


lo, hi = 0., .001
require(gap(lo) > 0 > gap(hi), 'J minus H bracket')
for _ in range(40):
    mid = (lo+hi)/2
    if gap(mid) > 0:
        lo = mid
    else:
        hi = mid
print(f'J and H expected rewards cross at {100*mid:.8f}% false positives per check.')
print('Expected outcomes in a balanced start and a late population, per fresh handoff')
print('scenario          mix        completion  premature     hold(s)     reward')
for name in ('baseline', 'neutral', 'accurate', 'sticky_alarm', 'late_receipts'):
    means, _ = evaluate(traces, next(d for d in SCENARIOS if d.name == name))
    shares = [float(next(row['macro_share'] for row in summaries
                         if key(row) == (name, '4000', p))) for p in POLICIES]
    for label, mix in [('start', [1/3]*3), ('late', shares)]:
        ok, bad, hold, reward = mix @ means
        print(f'{name:17} {label:7} {ok:12.7f} {bad:10.7f} {hold:11.6f} {reward:10.6f}')
