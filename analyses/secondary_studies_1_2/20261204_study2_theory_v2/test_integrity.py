import unittest
from theory import *
class ArtifactChecks(unittest.TestCase):
 def test_verification_report(self):
  v=read(HERE/'VERIFICATION.json');self.assertEqual(v['status'],'PASS');self.assertEqual(v['planned_trials'],92160);self.assertEqual(v['unique_menus'],640);self.assertLess(v['original_final_probability_max_error'],1e-9);self.assertEqual(v['original_files_changed'],0)
 def test_all_dispositions(self):
  a=read(HERE/'results/FINAL_RESPONSE_STRATA.json');a=[t for t in a if t['group']=='all'];self.assertEqual(sum(t['planned'] for t in a),92160);self.assertEqual(sum(t['valid'] for t in a),91731);self.assertEqual(sum(t['indifferent'] for t in a),380);self.assertEqual(sum(t['missing'] for t in a),1)
 def test_contrasts_complete(self):
  a=read(HERE/'results/ALL_2560_CONTRASTS.json');self.assertEqual(len(a),2560)
 def test_original_category_negative_control(self):
  a=read(HERE/'results/BANK_INFORMATION_PAIRED.json');self.assertTrue(all(abs(t['difference'])<1e-9 for t in a if t['model']=='category'))
 def test_standalone_scale_and_manual_magnitude(self):
  v=read(HERE/'VERIFICATION.json');self.assertLess(v['standalone_scale_max_error'],1e-9);self.assertLess(v['conditional_manual_magnitude_max_error'],1e-9)
 def test_sources_and_splits(self):
  v=read(HERE/'VERIFICATION.json');self.assertEqual(v['source_prediction_files_checked'],36);self.assertEqual(v['all_grouped_splits_disjoint'],True)
if __name__=='__main__':unittest.main()
