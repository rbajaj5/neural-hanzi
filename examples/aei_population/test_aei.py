import unittest

import numpy as np

from handoff import Design, Trace, evaluate, law, replay
from simulate import TEAM, initial, peers, simulate, wilson


class Ledger(unittest.TestCase):
    def setUp(self):
        self.traces = replay()
        self.d = Design('base')

    def test_logged_policies(self):
        self.assertEqual(len(self.traces), 16)
        means, _ = evaluate(self.traces, self.d)
        np.testing.assert_allclose(means[1], [.75, 0., 4.0975, .34025])

    def test_mass(self):
        for fp in (0, .001, 1):
            for t in self.traces:
                for p in 'JCH':
                    data = law(t, p, Design('x', fp=fp))
                    self.assertAlmostEqual(data[:, 0].sum(), 1)
                    self.assertTrue((data[:, 0] >= 0).all())
                    self.assertTrue((data[:, 1:3].sum(axis=1) <= 1).all())

    def test_false_alarm_exposure(self):
        t = next(t for t in self.traces if t.profile == 'failed_grasp')
        j = law(t, 'J', self.d)
        self.assertAlmostEqual(j[:, 0] @ j[:, 2], 1 - (1-self.d.fp)**24)
        self.assertEqual(j[-1, 3], 7.5)

    def test_missing_grasp_kept_if_sensor_is_correct(self):
        m, _ = evaluate(self.traces, Design('only_misses', fp=0, weights=(0, 0, 0, 1)))
        np.testing.assert_allclose(m, np.tile([0., 0., 7.5, -.75], (3, 1)))

    def test_correlated_readings(self):
        t = next(t for t in self.traces if t.profile == 'failed_grasp')
        for p in 'JH':
            data = law(t, p, Design('sticky', sticky=True))
            self.assertAlmostEqual(data[:, 0] @ data[:, 2], self.d.fp)

    def test_hybrid_needs_two_consecutive_readings(self):
        # Three readings at 1.8, 2.0, 2.2. Two adjacent positives in 3 of 8 sequences.
        t = Trace('failed_grasp', 0, np.inf, np.inf, 1.8, 2.2, 7.5)
        h = law(t, 'H', Design('coin', fp=.5))
        np.testing.assert_allclose(h[:, 0], [.25, .125, .625])
        np.testing.assert_allclose(h[:, 3], [2., 2.2, 7.5])

    def test_hybrid_trusts_early_receipt_and_J_ignores_it(self):
        t = self.traces[0]
        blind = Design('blind', fp=0, fn=1)
        self.assertEqual(law(t, 'H', blind)[0, 3], t.receipt)
        self.assertEqual(law(t, 'J', blind)[0, 3], t.cap)

    def test_synthetic_perfect_sensor_waits_for_sample(self):
        t = Trace('late_grasp', 0, 3.98, 4.04, 1.8, 6., 7.5)
        perfect = Design('perfect', fp=0, fn=0)
        self.assertEqual(law(t, 'J', perfect)[0, 3], 4.)
        self.assertEqual(law(t, 'H', perfect)[0, 3], 4.04)


class Population(unittest.TestCase):
    def test_peers(self):
        rng = np.random.default_rng(1)
        n = 3 * TEAM
        for mix in (0, 1):
            b = peers(rng, n, 100, mix)
            self.assertTrue(((b >= 0) & (b < n) & (b != np.arange(n))).all())
            self.assertTrue(((b // TEAM != np.arange(n) // TEAM) == mix).all())

    def test_random_balanced_starts(self):
        a = initial(np.random.default_rng(42), 240, 20, (1, 1, 1))
        for k in range(3):
            self.assertTrue(((a == k).sum(axis=1) == 80).all())

    def test_run_invariants_and_reproducibility(self):
        for sampled in (True, False):
            d = Design('small', groups=3, sampled=sampled, redraw=0)
            args = (d, 12, (50, 200), 20)
            result = simulate(*args)
            self.assertEqual(result, simulate(*args))
            _, summaries, rows, curve = result
            for t in (50, 200):
                ss = [s for s in summaries if s['horizon'] == t]
                self.assertAlmostEqual(sum(s['macro_share'] for s in ss), 1)
                self.assertLessEqual(sum(s['meso'] for s in ss), 1 + 1e-13)
                for k in range(12):
                    batch = [r for r in rows if r['horizon'] == t and r['replicate'] == k]
                    self.assertAlmostEqual(sum(r['macro_share'] for r in batch), 1)
                    for r in batch:
                        self.assertLessEqual(r['micro'], r['min_share']+1e-13)
                        self.assertEqual(r['dominant'], r['min_share'] >= .9)
                        if r['ever_unanimous']:
                            self.assertEqual(r['end_share'], 1)
                        if 0 <= r['first_unanimous'] <= t-19:
                            self.assertEqual((r['micro'], r['meso'], r['unanimous']), (1, 1, 1))
            for t in {r['round'] for r in curve}:
                self.assertAlmostEqual(sum(r['mean'] for r in curve if r['round'] == t), 1)

    def test_wilson_zero(self):
        lo, hi = wilson(0, 128)
        self.assertAlmostEqual(lo, 0.)
        self.assertAlmostEqual(hi, .02914, places=4)


if __name__ == '__main__':
    unittest.main()
