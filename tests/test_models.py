"""
Tests for models module.
"""

import unittest
import tempfile
import os
import pandas as pd
import numpy as np

from pypredict.models import ARIMAForecaster, ExponentialSmoothingForecaster, MovingAverageForecaster
from pypredict.exceptions import InsufficientDataError, ModelNotTrainedError


class TestARIMAForecaster(unittest.TestCase):
    """Test cases for ARIMAForecaster."""

    def setUp(self):
        """Set up test data."""
        self.data = pd.Series([600, 690, 780, 870, 960, 1050])
        self.forecaster = ARIMAForecaster()

    def test_initialization(self):
        """Test forecaster initialization."""
        self.assertFalse(self.forecaster.is_trained)
        self.assertIsNone(self.forecaster.model)

    def test_fit(self):
        """Test model training."""
        self.forecaster.fit(self.data)
        self.assertTrue(self.forecaster.is_trained)
        self.assertIsNotNone(self.forecaster.model)

    def test_fit_insufficient_data(self):
        """Test that insufficient data raises error."""
        with self.assertRaises(InsufficientDataError):
            self.forecaster.fit(pd.Series([600, 690]))

    def test_predict(self):
        """Test prediction."""
        self.forecaster.fit(self.data)
        predictions = self.forecaster.predict(n_periods=1)

        self.assertEqual(len(predictions), 1)
        self.assertIsInstance(predictions[0], (int, float, np.number))

    def test_predict_multiple(self):
        """Test multiple period prediction."""
        self.forecaster.fit(self.data)
        predictions = self.forecaster.predict(n_periods=3)

        self.assertEqual(len(predictions), 3)

    def test_predict_not_trained(self):
        """Test that predicting without training raises error."""
        with self.assertRaises(ModelNotTrainedError):
            self.forecaster.predict()

    def test_predict_with_confidence(self):
        """Test prediction with confidence intervals."""
        self.forecaster.fit(self.data)
        preds, lower, upper = self.forecaster.predict_with_confidence(n_periods=1)

        self.assertEqual(len(preds), 1)
        self.assertEqual(len(lower), 1)
        self.assertEqual(len(upper), 1)
        self.assertLess(lower[0], preds[0])
        self.assertGreater(upper[0], preds[0])

    def test_evaluate(self):
        """Test model evaluation."""
        self.forecaster.fit(self.data[:5])
        metrics = self.forecaster.evaluate(self.data[5:])

        self.assertIn('mae', metrics)
        self.assertIn('rmse', metrics)
        self.assertIn('mse', metrics)
        self.assertGreaterEqual(metrics['mae'], 0)

    def test_save_load(self):
        """Test model saving and loading."""
        self.forecaster.fit(self.data)

        with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as f:
            filepath = f.name

        try:
            self.forecaster.save(filepath)
            self.assertTrue(os.path.exists(filepath))

            new_forecaster = ARIMAForecaster()
            new_forecaster.load(filepath)

            self.assertTrue(new_forecaster.is_trained)
            self.assertIsNotNone(new_forecaster.model)
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

    def test_get_model_info(self):
        """Test getting model information."""
        self.forecaster.fit(self.data)
        info = self.forecaster.get_model_info()

        self.assertIn('model_type', info)
        self.assertIn('is_trained', info)
        self.assertTrue(info['is_trained'])


class TestExponentialSmoothingForecaster(unittest.TestCase):
    """Test cases for ExponentialSmoothingForecaster."""

    def setUp(self):
        """Set up test data."""
        self.data = pd.Series([600, 690, 780, 870, 960, 1050])
        self.forecaster = ExponentialSmoothingForecaster()

    def test_fit(self):
        """Test model training."""
        self.forecaster.fit(self.data)
        self.assertTrue(self.forecaster.is_trained)

    def test_predict(self):
        """Test prediction."""
        self.forecaster.fit(self.data)
        predictions = self.forecaster.predict(n_periods=1)

        self.assertEqual(len(predictions), 1)
        self.assertIsInstance(predictions[0], (int, float, np.number))


class TestMovingAverageForecaster(unittest.TestCase):
    """Test cases for MovingAverageForecaster."""

    def setUp(self):
        """Set up test data."""
        self.data = pd.Series([600, 690, 780, 870, 960])
        self.forecaster = MovingAverageForecaster(window_size=3)

    def test_fit(self):
        """Test model training."""
        self.forecaster.fit(self.data)
        self.assertTrue(self.forecaster.is_trained)

    def test_predict_simple(self):
        """Test simple moving average prediction."""
        self.forecaster.fit(self.data)
        predictions = self.forecaster.predict(n_periods=1)

        # Should be close to the mean of last 3 values
        expected = self.data.iloc[-3:].mean()
        self.assertAlmostEqual(predictions[0], expected, places=1)

    def test_predict_weighted(self):
        """Test weighted moving average prediction."""
        forecaster = MovingAverageForecaster(window_size=3, weighted=True)
        forecaster.fit(self.data)
        predictions = forecaster.predict(n_periods=1)

        self.assertEqual(len(predictions), 1)

    def test_predict_multiple(self):
        """Test multiple period prediction."""
        self.forecaster.fit(self.data)
        predictions = self.forecaster.predict(n_periods=3)

        self.assertEqual(len(predictions), 3)
        # All predictions should be the same (naive approach)
        self.assertTrue(np.all(predictions == predictions[0]))


if __name__ == '__main__':
    unittest.main()
