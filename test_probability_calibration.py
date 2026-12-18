import unittest
from dataclasses import replace
import numpy as np
from experiment_probability_calibration import design,apply_calibrator
from prices import candidates
from test_solution import dialogue


class ProbabilityCalibrationTest(unittest.TestCase):
    def test_features_ignore_target_and_extreme_probabilities_stay_finite(self):
        chat = dialogue("За 120 или 150",target="150")
        a = candidates(chat)
        b = candidates(replace(chat,target="NONE"))
        first = design(a,np.array([0.,1.]),"category")
        self.assertTrue(np.array_equal(first,design(b,np.array([0.,1.]),"category")))
        self.assertTrue(np.isfinite(first).all())

    def test_serialized_global_calibration_uses_log_odds(self):
        items = candidates(dialogue("За 120 или 150"))
        model = {"method":"global","coef":[1.],"intercept":0.,
                 "categories":["Goods","Transport","Realty","Services"]}
        result = apply_calibrator(items,np.array([.2,.8]),model)
        np.testing.assert_allclose(result,[.2,.8])


if __name__=="__main__":
    unittest.main()
