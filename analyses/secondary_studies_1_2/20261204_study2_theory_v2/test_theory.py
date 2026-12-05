import unittest
import numpy as np
from theory import association, unique_favorite, accuracy, paired_mean
class ReferenceTests(unittest.TestCase):
 def test_centered_relationship(self):
  # Two category intercepts must not create a within-category association.
  x=np.array([[0.,10.],[1.,11.],[2.,12.]])
  y=np.array([[.1,.7],[.2,.8],[.3,.9]])
  self.assertAlmostEqual(association(x,y,np.ones_like(x),within=True)['slope'],.1)
 def test_ties(self):
  np.testing.assert_array_equal(unique_favorite([[1,1,0],[0,2,1]]),[-1,1])
 def test_accuracy(self):
  self.assertEqual(accuracy([.5,.5,0],1),(.0,.5))
 def test_paired_no_imputation(self):
  a=np.array([[.2,np.nan],[.1,.3]])
  m,n=paired_mean(a);np.testing.assert_allclose(m,[.2,.2]);np.testing.assert_array_equal(n,[1,2])
if __name__=='__main__':unittest.main()
