"""
Compatibility wrapper for running all tests.

This file is maintained for backward compatibility.
Use 'python -m unittest discover tests' for running the complete test suite.
"""

import unittest
import sys

# Import all test modules
from tests.test_time_utils import TestTimeConverter
from tests.test_models import TestARIMAForecaster, TestExponentialSmoothingForecaster, TestMovingAverageForecaster
from tests.test_predictor import TestEventPredictor


def suite():
    """Create a test suite containing all tests."""
    test_suite = unittest.TestSuite()

    # Add all test cases
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestTimeConverter))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestARIMAForecaster))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestExponentialSmoothingForecaster))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestMovingAverageForecaster))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestEventPredictor))

    return test_suite


if __name__ == '__main__':
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite())
    sys.exit(0 if result.wasSuccessful() else 1)
