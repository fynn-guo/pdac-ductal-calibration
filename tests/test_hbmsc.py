"""Unit & regression tests for HB-MSC package."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from hbmsc import (
    fit_layer1_partial_pooling,
    fit_layer2_survival_meta,
    run_layer2_loco_ppc,
    fit_layer3_jzs_attribution,
    rank_inverse_normal,
    DeconfSurv,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "summary_results"


class TestHBMSC(unittest.TestCase):
    def test_layer1_pdac_reproduction(self):
        sh = pd.read_csv(DATA_DIR / "bayes_layer1_tumor_shrinkage.csv")
        res = fit_layer1_partial_pooling(sh["raw_delta"], sh["n_EMT"], sh["n_Mal"])
        self.assertAlmostEqual(res["mu_median"], -0.226, delta=0.01)
        self.assertGreater(res["P_mu_lt_0"], 0.98)
        self.assertGreater(res["log10_BF_hier_vs_pool"], 4.0)
        self.assertTrue(all(0.0 < b < 1.0 for b in res["shrinkage_B_mean"]))

    def test_layer2_pdac_and_loco(self):
        c2 = pd.read_csv(DATA_DIR / "bayes_layer2_cohort_inputs.csv")
        rp = fit_layer2_survival_meta(c2["beta_PDAC8"], c2["se_PDAC8"])
        rm = fit_layer2_survival_meta(c2["beta_Moffitt"], c2["se_Moffitt"])
        rd = fit_layer2_survival_meta(c2["beta_Moffitt_minus_PDAC8"], c2["se_Moffitt_minus_PDAC8"])
        self.assertGreater(rm["P_HR_gt_MCID"], 0.94)
        self.assertLess(rp["P_HR_gt_MCID"], 0.50)
        self.assertGreater(rd["P_HR_gt_1_00"], 0.97)
        loco = run_layer2_loco_ppc(c2["cohort"], c2["beta_PDAC8"], c2["se_PDAC8"])
        self.assertEqual(int(loco["covered_by_95_PrI"].sum()), 5)

    def test_layer3_synthetic_confounder_detection(self):
        rng = np.random.default_rng(42)
        n = 150
        x_int = rng.normal(0, 1, n)
        x_conf = rng.normal(0, 1, n)
        y = 0.75 * x_conf + rng.normal(0, 0.65, n)
        res = fit_layer3_jzs_attribution(y, x_int, x_conf, use_rank_int=True)
        self.assertGreater(res["log10_BF_Confounder_vs_Intrinsic"], 10.0)
        self.assertGreater(res["R2_M2_Confounder"], 0.35)
        self.assertLess(res["R2_M1_Intrinsic"], 0.05)

    def test_rank_int_zero_mean(self):
        z = rank_inverse_normal([1, 2, 3, 100, 1000])
        self.assertAlmostEqual(float(np.mean(z)), 0.0, places=6)

    def test_deconfsurv_fit_predict(self):
        rng = np.random.default_rng(7)
        n = 180
        cohorts = np.repeat(["C1", "C2", "C3"], 60)
        C = rng.normal(0, 1, (n, 2))
        z_true = rng.normal(0, 1, n)
        X = np.column_stack([z_true + 0.8 * C[:, 0], -0.6 * z_true + 0.5 * C[:, 1], rng.normal(0, 1, n)])
        T = rng.exponential(scale=np.exp(-0.7 * z_true))
        E = np.ones(n, dtype=int)
        m = DeconfSurv(use_orthogonalization=True, use_invariance=True).fit(X[:120], C[:120], T[:120], E[:120], cohorts[:120])
        preds = m.predict(X[120:], C[120:])
        self.assertEqual(len(preds), 60)
        self.assertGreater(float(np.corrcoef(preds, z_true[120:])[0, 1]), 0.6)


if __name__ == "__main__":
    unittest.main()
