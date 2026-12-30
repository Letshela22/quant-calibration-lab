"""Run with python -m unittest discover -s volatility_surface/tests -t . -v."""
import unittest
from math import exp, sqrt
import numpy as np
import pandas as pd
from calib import bs_price
from volatility_surface.pricing import price, implied_vol
from volatility_surface.run import ROOT, evaluate, exceptions, fit, prepare
from volatility_surface.simulate import generate, mixture
from volatility_surface.surface import Smile, Surface, calibrate


class PricingTests(unittest.TestCase):
    def test_atm_reference(self):
        # F = K = 100, D = T = 1, vol = 20%. C = 100(2 Phi(0.1)-1).
        self.assertAlmostEqual(price(100, 100, 1, 1, .2, "C"), 7.96556745541, places=9)

    def test_parity_and_recovery(self):
        for strike in (85., 100., 115.):
            for t in (.25, 1.):
                args = (100., strike, t, exp(-.06*t))
                c, p = [price(*args, .27, kind) for kind in ("C", "P")]
                self.assertAlmostEqual(c - p, args[-1]*(100-strike), places=10)
                for mid, kind in ((p, "P"), (c, "C")):
                    self.assertAlmostEqual(implied_vol(mid, *args, kind), .27, places=10)
                    # Recover spot from the same forward at r=6%, q=2%.
                    spot = args[0] * exp(-.04*t)
                    benchmark = bs_price(spot, strike, t, .06, .02, .27, call=kind == "C")
                    self.assertAlmostEqual(mid, benchmark, places=10)

    def test_bounds_and_bad_contract(self):
        for bad in (10, 100, -1, np.nan):
            with self.assertRaises(ValueError):
                implied_vol(bad, 100, 90, .5, 1., "C")
        for bad in ("X", ""):
            with self.assertRaises(ValueError):
                price(100, 100, .5, .98, .2, bad)

    def test_generator_preserves_forward(self):
        c, p = [mixture(110., 103., .8, .96, side) for side in ("C", "P")]
        self.assertAlmostEqual(c-p, .96*7, places=10)


class SmileTests(unittest.TestCase):
    def test_derivatives(self):
        s = Smile.from_floor(.01, .12, -.6, .05, .18)
        x, eps = -.1, 1e-5
        w, wp, wpp = s.terms(x)
        lo, hi = s.terms(x-eps)[0], s.terms(x+eps)[0]
        self.assertAlmostEqual(wp, (hi-lo)/(2*eps), places=7)
        self.assertAlmostEqual(wpp, (hi+lo-2*w)/eps**2, places=5)
        argmin = s.m - s.rho*s.sigma/sqrt(1-s.rho**2)
        self.assertAlmostEqual(s.terms(argmin)[0], .01)

    def test_exact_smile(self):
        k = np.linspace(-.16, .16, 17)
        w = Smile(.008, .04, -.42, .02, .09).terms(k)[0]
        fitted, _, _ = calibrate(k, np.sqrt(w/.5), .5)
        np.testing.assert_allclose(fitted.terms(k)[0], w, atol=1e-9)

    def test_interpolate_variance_and_reject_extrapolation(self):
        a, b = Smile(.02, .02, -.4, 0, .1), Smile(.05, .04, -.5, 0, .15)
        s = Surface({100:a, 200:b})
        self.assertAlmostEqual(s.iv(0, 125)**2 * 125/365,
                               .75*a.terms(0)[0] + .25*b.terms(0)[0])
        for k, d in [(0, 99), (0, 201), (.17, 150), (np.nan, 150)]:
            with self.assertRaises(ValueError):
                s.iv(k, d)

    def test_calendar_alarm(self):
        s = Surface({30:Smile(.1,.01,0,0,.1), 60:Smile(.05,.01,0,0,.1)})
        self.assertGreater(s.check()["calendar_decreases"], 0)

    def test_butterfly_alarm(self):
        # A deliberately extreme, positive-variance smile with negative g.
        s = Smile.from_floor(.001, .85, 0, 0, .005)
        self.assertGreater(Surface({30:s,60:s}).check()["negative_g"], 0)


class ChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(ROOT/"data"/"quotes.csv")
        cls.q, cls.surf, cls.params, cls.metrics, cls.checks = evaluate(cls.raw)

    def test_reproducible_fixture(self):
        pd.testing.assert_frame_equal(self.raw, generate(), check_exact=False, rtol=1e-10)

    def test_invalid_input(self):
        for name, bad in [("ask", 0), ("bid", -1), ("days", 0), ("forward", 10),
                          ("strike", np.nan), ("split", "tenor"), ("side", "Z")]:
            data = self.raw.copy()
            data.loc[0, name] = bad
            with self.assertRaises(ValueError):
                prepare(data)
        with self.assertRaises(ValueError):
            prepare(pd.concat([self.raw, self.raw.iloc[[0]]]))

    def test_split_integrity(self):
        self.assertEqual(self.q.split.value_counts().to_dict(), {"fit":78, "strike":24, "tenor":17})
        self.assertNotIn(135, self.surf.days)
        self.assertEqual(len(self.surf.days), 6)
        with self.assertRaises(ValueError):
            fit(self.q)

    def test_holdouts_cannot_move_surface(self):
        q = self.raw.copy()
        q.loc[q.split.ne("fit"), ["bid","ask"]] *= 1.05
        other = evaluate(q)[0]
        np.testing.assert_allclose(self.q.svi, other.svi, atol=1e-11)
        self.assertGreater(np.max(np.abs(self.q.iv-other.iv)), .001)

    def test_sql_reconciliation_and_ranking(self):
        breaks = exceptions(self.q)
        self.assertEqual(len(breaks), 13)
        self.assertEqual(breaks.iloc[0].days, 30)
        self.assertTrue((breaks.gap_points > 0).all())
        self.assertAlmostEqual(breaks.iloc[0].k, -.12)
        self.assertAlmostEqual(breaks.iloc[0].vol_error_bp, -29.627, places=2)
        tampered = self.q.copy()
        tampered.loc[:, "in_spread"] = True
        with self.assertRaises(ArithmeticError):
            exceptions(tampered)

    def test_result_and_grid(self):
        self.assertEqual(self.checks["negative_g"] + self.checks["calendar_decreases"], 0)
        self.assertEqual(self.checks["k_count"]*self.checks["days_count"], 107856)
        m = self.metrics.set_index("split")
        self.assertAlmostEqual(m.loc["holdout","svi_rmse_bp"], 9.01, delta=.05)
        self.assertAlmostEqual(m.loc["holdout","linear_rmse_bp"], 6.46, delta=.02)
        self.assertEqual(m.loc["holdout","in_spread"], 28)
        self.assertLess(m.loc["tenor","svi_rmse_bp"], m.loc["tenor","linear_rmse_bp"])


if __name__ == "__main__":
    unittest.main()
