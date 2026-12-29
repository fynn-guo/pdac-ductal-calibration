"""Regression tests for the aggregate results distributed with version 3.2.0."""
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
import hbmsc
ROOT = Path(__file__).resolve().parents[1]

def read(name):
    return pd.read_csv(ROOT / 'results' / (name+'.csv'))

class Reporting(unittest.TestCase):
    def test_release(self):
        self.assertEqual(hbmsc.__version__, '3.2.0')
        data = pd.read_csv(ROOT/'summary_results/bayes_layer2_cohort_inputs.csv')
        self.assertEqual((data.n.sum(), data.deaths.sum()), (595,374))

    def test_paired_direction(self):
        d = read('specimens').query("gate=='all' and program=='Moffitt.Basal.25'")
        x = d.query("dropped=='none'").iloc[0]
        self.assertEqual(x.n, 19)
        self.assertTrue(x.paired_cells > 0 > x.paired_mean and x.mu < 0)
        omit = d.query("dropped!='none' and dropped!='T12+T19'")
        self.assertEqual(omit.dropped.nunique(), 19)
        self.assertTrue((omit.mu < 0).all())
        self.assertTrue(x.log10BF > 4 and omit.loc[omit.dropped=='T19','log10BF'].iloc[0]<0)

    def test_coverage(self):
        s = read('simulation').query("arm=='raw'")
        self.assertEqual(s.groupby('scenario').n.first().sum(),12000)
        r = read('reference_size')
        self.assertEqual(r.groupby(['truth','reference_n']).replicates.first().sum(),6000)
        x = r.query('truth==0 and reference_n==100').set_index('method')
        self.assertAlmostEqual(x.loc['HB-MSC plug-in','coverage'],.636,delta=.01)
        self.assertAlmostEqual(x.loc['HB-MSC propagated','coverage'],.967,delta=.01)

    def test_benchmark(self):
        a = read('loco_recheck').set_index('model')
        self.assertEqual(a.shape,(16,6))
        np.testing.assert_allclose(a.iloc[:,:5].mean(axis=1),a['mean'])
        for _, x in read('paired_fixed_oof').iterrows():
            self.assertAlmostEqual(a.loc[x.A,'mean']-a.loc[x.B,'mean'],x.delta_A_minus_B)
            if x.B == 'ridge9':
                self.assertTrue(x.lo < 0 < x.hi)

    def test_external(self):
        x=read('regulons')
        self.assertEqual(len(x),227)
        ext=x[x.unit_BH_227<.05]
        self.assertEqual(len(ext),24)
        both=ext[ext.CRA_q<.01]
        self.assertEqual(len(both),20)
        self.assertTrue(both.same_direction.all())
