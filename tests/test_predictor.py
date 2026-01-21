"""
Tests for predictor module.
"""

import unittest
import tempfile
import os

from pypredict.predictor import EventPredictor
from pypredict.exceptions import InsufficientDataError, InvalidConfigurationError


class TestEventPredictor(unittest.TestCase):
    """Test cases for EventPredictor class."""

    def setUp(self):
        """Set up test data."""
        self.event_times = ['10:00', '11:30', '13:00', '14:30', '16:00', '17:30', '19:00', '20:30']
        self.predictor = EventPredictor(self.event_times, test_size=0.2)

    def test_initialization(self):
        """Test predictor initialization."""
        self.assertEqual(len(self.predictor.time_series), 8)
        self.assertIsNotNone(self.predictor.model)
        self.assertIsNotNone(self.predictor.statistics)
        self.assertIsNotNone(self.predictor.pattern_info)

    def test_invalid_model_type(self):
        """Test that invalid model type raises error."""
        with self.assertRaises(InvalidConfigurationError):
            EventPredictor(self.event_times, model_type='invalid_model')

    def test_invalid_test_size(self):
        """Test that invalid test size raises error."""
        with self.assertRaises(InvalidConfigurationError):
            EventPredictor(self.event_times, test_size=1.5)

    def test_insufficient_data(self):
        """Test that insufficient data raises error."""
        with self.assertRaises(InsufficientDataError):
            EventPredictor(['10:00', '11:00'])

    def test_train(self):
        """Test model training."""
        self.predictor.train()
        self.assertTrue(self.predictor.model.is_trained)

    def test_predict_next(self):
        """Test next event prediction."""
        self.predictor.train()
        result = self.predictor.predict_next()

        self.assertIn('predictions', result)
        self.assertIn('model_type', result)
        self.assertEqual(len(result['predictions']), 1)
        self.assertRegex(result['predictions'][0], r'^\d{2}:\d{2}$')

    def test_predict_multiple_events(self):
        """Test multiple event prediction."""
        self.predictor.train()
        result = self.predictor.predict_next(n_events=3)

        self.assertEqual(len(result['predictions']), 3)

    def test_predict_with_confidence(self):
        """Test prediction with confidence intervals."""
        self.predictor.train()
        result = self.predictor.predict_next(return_confidence=True)

        self.assertIn('confidence_intervals', result)
        self.assertIn('confidence_level', result)
        self.assertEqual(len(result['confidence_intervals']), 1)

        ci = result['confidence_intervals'][0]
        self.assertIn('lower', ci)
        self.assertIn('upper', ci)

    def test_evaluate(self):
        """Test model evaluation."""
        self.predictor.train()
        metrics = self.predictor.evaluate()

        self.assertIsNotNone(metrics)
        self.assertIn('mae', metrics)
        self.assertIn('rmse', metrics)

    def test_evaluate_no_test_data(self):
        """Test evaluation with no test data."""
        predictor = EventPredictor(self.event_times, test_size=0.0)
        predictor.train()
        metrics = predictor.evaluate()

        self.assertIsNone(metrics)

    def test_cross_validate(self):
        """Test cross-validation."""
        self.predictor.train()
        cv_results = self.predictor.cross_validate(n_splits=3)

        self.assertIn('mae_mean', cv_results)
        self.assertIn('rmse_mean', cv_results)
        self.assertIn('mae_scores', cv_results)

    def test_get_analysis(self):
        """Test getting analysis."""
        self.predictor.train()
        analysis = self.predictor.get_analysis()

        self.assertIn('event_count', analysis)
        self.assertIn('statistics', analysis)
        self.assertIn('pattern_info', analysis)
        self.assertIn('model_info', analysis)

    def test_save_load_model(self):
        """Test model saving and loading."""
        self.predictor.train()

        with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as f:
            filepath = f.name

        try:
            self.predictor.save_model(filepath)
            self.assertTrue(os.path.exists(filepath))

            new_predictor = EventPredictor(self.event_times)
            new_predictor.load_model(filepath)

            self.assertTrue(new_predictor.model.is_trained)
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

    def test_different_models(self):
        """Test different forecasting models."""
        models = ['arima', 'exponential_smoothing', 'moving_average']

        for model_type in models:
            predictor = EventPredictor(self.event_times, model_type=model_type, test_size=0.2)
            predictor.train()
            result = predictor.predict_next()

            self.assertEqual(result['model_type'], model_type)
            self.assertEqual(len(result['predictions']), 1)

    def test_from_file(self):
        """Test creating predictor from file."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write('\n'.join(self.event_times))
            filepath = f.name

        try:
            predictor = EventPredictor.from_file(filepath)
            self.assertEqual(len(predictor.time_series), 8)
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)


if __name__ == '__main__':
    unittest.main()
