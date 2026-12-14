"""Automated tests for the study-time statistics mini-lab."""
import unittest
import numpy as np
from study_statistics import (
    STUDY_HOURS, QUIZ_MARKS, summarize, correlation, covariance,
    gradient_descent, validate_paired_data
)


class StudyStatisticsTests(unittest.TestCase):
    def test_mean_matches_hand_calculation(self):
        self.assertAlmostEqual(summarize([1, 2, 3, 4])["mean"], 2.5, places=10)

    def test_population_and_sample_variance(self):
        result = summarize([1, 2, 3, 4])
        self.assertAlmostEqual(result["population_variance"], 1.25, places=10)
        self.assertAlmostEqual(result["sample_variance"], 5 / 3, places=10)

    def test_eight_observations_and_positive_association(self):
        self.assertEqual(len(STUDY_HOURS), 8)
        self.assertEqual(len(QUIZ_MARKS), 8)
        self.assertGreater(correlation(STUDY_HOURS, QUIZ_MARKS), 0)

    def test_constant_vector_correlation_is_undefined(self):
        self.assertIsNone(correlation([5] * 8, QUIZ_MARKS))

    def test_outlier_increases_mean_and_population_variance(self):
        original = summarize(STUDY_HOURS)
        changed = STUDY_HOURS.copy()
        changed[-1] = 25
        altered = summarize(changed)
        self.assertGreater(altered["mean"], original["mean"])
        self.assertGreater(altered["population_variance"], original["population_variance"])

    def test_dot_product_known_result(self):
        self.assertEqual(float(np.dot([1, 2, 3], [4, 5, 6])), 32.0)

    def test_covariance_is_finite(self):
        self.assertTrue(np.isfinite(covariance(STUDY_HOURS, QUIZ_MARKS)))

    def test_gradient_descent_losses_decrease(self):
        for rate in (0.01, 0.1):
            _, _, losses = gradient_descent(STUDY_HOURS, QUIZ_MARKS, rate)
            self.assertEqual(len(losses), 201)
            self.assertLess(losses[-1], losses[0])

    def test_mismatched_input_lengths_raise_error(self):
        with self.assertRaises(ValueError):
            validate_paired_data([1, 2], [10])

    def test_single_value_sample_variance_is_not_available(self):
        self.assertIsNone(summarize([7])["sample_variance"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
