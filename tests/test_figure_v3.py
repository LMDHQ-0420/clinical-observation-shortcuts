"""Targeted checks for the frozen v3 figure migration."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
class FigureV3Tests(unittest.TestCase):
 def test_matched_pairs_and_absent_failures(self):
  b=pd.read_csv(ROOT/'outputs/exp2/matched_task_balance.csv.gz');c=pd.read_csv(ROOT/'outputs/figure_data/fig2c.csv.gz');d=pd.read_csv(ROOT/'outputs/figure_data/fig2b.csv.gz')
  self.assertEqual((len(b),int(b.balance_pass.sum())),(125,107));self.assertEqual((len(c),len(d)),(535,535));self.assertFalse(c.duplicated(['task','model','window_h','seed']).any());self.assertTrue(c[['original_gain','matched_gain']].notna().all().all());self.assertEqual(625-len(d),90);self.assertTrue((c.fit_id_full_model_original==c.fit_id_full_model_matched).all());self.assertTrue((c.fit_id_clinical_state_treatment_original==c.fit_id_clinical_state_treatment_matched).all())
 def test_gain_additivity_and_calibration_sign(self):
  g=pd.read_csv(ROOT/'outputs/exp3/gain_components.csv.gz');self.assertLess(np.max(np.abs(g.combined_gain-g.treatment_gain-g.observation_gain)),1e-10)
  p=pd.read_csv(ROOT/'outputs/figure_statistics/calibration_contrasts.csv.gz');self.assertTrue(np.allclose(p.brier_error_increase,p.brier_full-p.brier_reference,equal_nan=True));self.assertTrue(np.allclose(p.observation_gain,p.auroc_full-p.auroc_reference,equal_nan=True))
 def test_hospital_units(self):
  d=pd.read_csv(ROOT/'outputs/figure_data/fig5d.csv.gz');s=pd.read_csv(ROOT/'outputs/figure_statistics/calibration_contrast_summary.csv.gz');self.assertEqual(d.groupby('model').hospital_id.nunique().to_dict(),{'lgbm':148,'lr':148});self.assertFalse(d.duplicated(['model','hospital_id']).any());self.assertEqual(s[s.scope=='sensitivity_58'].set_index('model').n_hospitals.to_dict(),{'lgbm':58,'lr':58});self.assertTrue((s.bootstrap_valid==5000).all())
 def test_reliability_hospital_weight(self):
  d=pd.read_csv(ROOT/'outputs/figure_data/fig5c.csv.gz');target=d[(d.model=='lr')&(d.seed==42)&(d.predictor_set=='full_model')&(d.bin_index==0)].iloc[0]
  ids=set(pd.read_csv(ROOT/'outputs/figure_data/fig5d.csv.gz').hospital_id);b=pd.read_csv(ROOT/'outputs/exp5/calibration_bins.csv.gz');m=pd.read_csv(ROOT/'outputs/exp5/calibration_metrics.csv.gz');b=b[(b.task=='inhosp_mortality')&(b.dataset=='eicu')&(b.window_h==24)&(b.model=='lr')&(b.seed==42)&(b.predictor_set=='full_model')&(b.variant=='source_calibrated')&(b.scope=='hospital')&(b.hospital_id.isin(ids))&(b.bin_index==0)].copy();m=m[(m.task=='inhosp_mortality')&(m.dataset=='eicu')&(m.window_h==24)&(m.model=='lr')&(m.seed==42)&(m.predictor_set=='full_model')&(m.variant=='source_calibrated')&(m.scope=='hospital')&(m.hospital_id.isin(ids))][['hospital_id','n']].rename(columns={'n':'N'});b=b.merge(m,on='hospital_id',validate='one_to_one');weight=b.n/b.N;self.assertAlmostEqual(target.predicted_risk,(weight*b.predicted_mean).sum()/weight.sum(),places=12);self.assertAlmostEqual(target.observed_risk,(b.n_positive/b.N).sum()/weight.sum(),places=12)
if __name__=='__main__':unittest.main()
