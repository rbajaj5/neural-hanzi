"""Independent stratified simulation, using integer centiseconds after issue."""
import json
from pathlib import Path

import numpy as np

traces = Path(__file__).resolve().parents[1] / "tray_handoff/evidence/summary.json"
episodes = [e for e in json.loads(traces.read_text())["episodes"] if e["policy"] == "queue_aware"]
assert len(episodes) == 16
rng = np.random.default_rng(114118)
batch, repeats = 25000, 40
n = batch * repeats
means, variances = [], []
for e in episodes:
    support = 10000 if e["receiver_commit_s"] is None else round(100 * e["receiver_commit_s"]) - 250
    receipt = min((round(100 * x["t"]) - 250 for x in e["events"]
                   if x["event"] == "SUPPORT_RECEIPT"), default=10000)
    totals = np.zeros((3, 5))
    squares = np.zeros_like(totals)
    for _ in range(repeats):
        release = np.array([[10000, receipt, receipt]] * batch, dtype=np.int32).T
        last = np.zeros(batch, dtype=bool)
        for t in range(140, 601, 20):
            positive = rng.random(batch) < (.95 if t >= support else .001)
            release[0, positive & (release[0] > t)] = t
            if t >= 180:
                release[2, positive & last & (release[2] > t)] = t
                last = positive
        abort = release > 600
        unsafe = ~abort & (release < support)
        success = ~abort & ~unsafe
        hold = np.where(abort, 750, release) / 100
        reward = success - 5 * unsafe - .1 * hold
        for k, x in enumerate((success, unsafe, abort, hold, reward)):
            totals[:, k] += x.sum(axis=1)
            squares[:, k] += (x * x).sum(axis=1)
    means.append(totals / n)
    variances.append(np.maximum(0., squares - totals**2 / n) / (n - 1))
mean = np.mean(means, axis=0)
se = np.sqrt(np.sum(variances, axis=0) / n) / len(episodes)
print("Per-policy draws", n * len(episodes), "Fixed traces", len(episodes))
for code, row, sigma in zip("JCH", mean, se):
    print(code)
    for metric, x, d in zip(["success", "unsafe", "abort", "hold", "reward"], row, sigma):
        print(f"{metric:10} {x:.10f} (SE {d:.10f})")

# Compare only after generating the independent samples.
from handoff import Design, evaluate, replay

target, _ = evaluate(replay(), Design("baseline"))
if not np.all(np.abs(mean[:, [0, 1, 3, 4]] - target) <= 6 * se[:, [0, 1, 3, 4]] + 1e-10):
    raise ValueError("Independent replay deviates by over six Monte Carlo SEs")
print("PASS: all twelve estimates agree within six simulation standard errors.")
