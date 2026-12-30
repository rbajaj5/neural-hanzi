"""Replay the original ledger, then model local sensing on the archived task clocks."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys

import numpy as np

TRAY = Path(__file__).resolve().parents[1] / 'tray_handoff'
sys.path.insert(0, str(TRAY))
from protocol import Handoff  # noqa: E402

POLICIES = ('J', 'C', 'H')
PROFILES = ('timely', 'late_grasp', 'late_receipt', 'failed_grasp')


@dataclass(frozen=True)
class Trace:
    profile: str
    seed: int
    support: float     # Seconds after request, infinity for a missed grasp
    receipt: float     # Ledger-authorized release time, infinity if absent
    timeout: float
    deadline: float
    cap: float


@dataclass(frozen=True)
class Design:
    name: str
    fp: float = .001
    fn: float = .05
    penalty: float = 5.
    wait: float = .1
    weights: tuple = (.25, .25, .25, .25)
    beta: float = 4.
    mix: float = .1
    redraw: float = .002
    start: tuple = (1, 1, 1)
    groups: int = 15
    sampled: bool = False
    sticky: bool = False


def replay():
    """Run the shipped state machine on both sets of logs, including late ACKs."""
    archive = json.loads((TRAY / 'evidence/summary.json').read_text())
    cfg = json.loads((TRAY / 'config.json').read_text())
    if cfg != archive['config']:
        raise ValueError('Tray configuration changed')
    t0, timeout, deadline = (cfg[k] for k in
                             ('command_issue_s', 'timeout_s', 'abort_after_s'))
    cap = cfg['duration_s'] - t0
    traces = []
    seen = set()
    for ep in archive['episodes']:
        key = ep['policy'], ep['profile'], ep['seed']
        if key in seen:
            raise ValueError(f'Duplicate episode {key}')
        seen.add(key)
        ledger = Handoff(ep['policy'], t0, timeout, deadline)
        acks = [e for e in ep['events'] if e['event'] == 'SUPPORT_RECEIPT']
        for t in sorted({t0, t0 + timeout, t0 + deadline, *(a['t'] for a in acks)}):
            for a in acks:
                if t == a['t']:
                    ledger.receive(dict(task_id='tray-001', kind='SUPPORT_COMMITTED',
                                        observed_s=a['observed_s']), t)
            ledger.update(t)
        support = ep['receiver_commit_s']
        released = ledger.released_s
        unsafe = released is not None and (support is None or released < support)
        hold = cap if released is None else released - t0
        if (released != ep['release_s'] or ledger.aborted != ep['aborted']
                or unsafe != ep['unsupported_release']
                or (released is not None and not unsafe) != ep['completed_handoff']
                or abs(hold - ep['retention_after_issue_s']) > 1e-8):
            raise ValueError(f'Ledger mismatch {key}')
        if ep['policy'] == 'queue_aware':
            def relative(t):
                return np.inf if t is None else round(t - t0, 8)
            traces.append(Trace(ep['profile'], ep['seed'], relative(support),
                                relative(released), timeout, deadline, cap))
    required = {(p, a, s) for p in ('timeout', 'queue_aware') for a in PROFILES
                for s in range(cfg['seed_start'], cfg['seed_start'] + cfg['seeds'])}
    if seen != required or len(seen) != 32:
        raise ValueError('Expected all 32 archived episodes')
    return traces


def law(trace, policy, design):
    """Return (probability, completion, premature, retention, score) per event.

    Hidden support affects only the sensor distribution and scoring.
    J needs one reading. H needs two in a row after the timeout or a receipt.
    C and H share the original queue-aware receipt and abort logic.
    """
    if policy not in POLICIES or not (0 <= design.fp <= 1 and 0 <= design.fn <= 1):
        raise ValueError('Invalid policy or sensor probabilities')
    if design.sticky and policy != 'C':
        # One shared alarm bit until support, with the same per-check marginal.
        mixture = []
        for alarm, mass in ((0., 1-design.fp), (1., design.fp)):
            if mass:
                events = law(trace, policy, replace(design, sticky=False, fp=alarm))
                events[:, 0] *= mass
                mixture.append(events)
        return np.vstack(mixture)
    ack = np.inf if policy == 'J' else trace.receipt
    rows = []

    def record(mass, t):
        if mass == 0:
            return
        ok = int(t is not None and t >= trace.support)
        bad = int(t is not None and t < trace.support)
        hold = trace.cap if t is None else t
        score = ok - design.penalty * bad - design.wait * hold
        rows.append((mass, ok, bad, hold, score))

    # u, v are unresolved masses with zero and one prior consecutive successes.
    u, v = 1., 0.
    if policy != 'C':
        for k in range(7, int(round(5 * trace.deadline)) + 1):
            t = k / 5
            if t >= ack:
                break
            if policy == 'H' and t < trace.timeout:
                continue
            p = design.fp if t < trace.support else 1 - design.fn
            if policy == 'J':
                record(u * p, t)
                u *= 1 - p
            else:
                record(v * p, t)
                u, v = (u + v) * (1 - p), u * p
    record(u + v, ack if ack <= trace.deadline else None)
    result = np.array(rows)
    if abs(result[:, 0].sum() - 1) > 1e-12:
        raise ValueError('Lost probability mass')
    return result


def evaluate(traces, d):
    """Integrate over sensor noise. Retain CDF inputs for noisy feedback."""
    if len(d.weights) != 4 or min(d.weights) < 0 or abs(sum(d.weights)-1) > 1e-12:
        raise ValueError('Specify a distribution over the four profiles')
    probabilities = [d.weights[PROFILES.index(t.profile)] /
                     sum(v.profile == t.profile for v in traces) for t in traces]
    laws = [[law(t, p, d) for t in traces] for p in POLICIES]
    by_trace = np.array([[x[:, 0] @ x[:, 1:] for x in row] for row in laws])
    means = np.einsum('i,pij->pj', probabilities, by_trace)
    return means, laws


def sample_scores(laws, rng, size):
    """One matched panel of all 16 clocks per group, independent policy sensors."""
    scores = np.zeros((*size, 3))
    for p, row in enumerate(laws):
        for x in row:
            cumulative = x[:, 0].cumsum()
            cumulative[-1] = 1.
            if len(x) > 1:
                scores[..., p] += x[np.searchsorted(cumulative, rng.random(size)), -1]
            else:
                scores[..., p] += x[0, -1]
        scores[..., p] /= len(row)
    return scores
