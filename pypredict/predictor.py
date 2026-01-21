"""
Main event prediction engine for PyPredict.

Orchestrates data preprocessing, model training, and prediction generation.
"""

from typing import List, Optional, Dict, Any, Tuple
import pandas as pd
import numpy as np

from .models import BaseForecaster, ARIMAForecaster, ExponentialSmoothingForecaster, MovingAverageForecaster
from .time_utils import TimeConverter
from .exceptions import InsufficientDataError, InvalidConfigurationError
from .logger import get_logger

logger = get_logger(__name__)


class EventPredictor:
    """
    Main class for predicting future event times.

    Supports multiple forecasting models and provides comprehensive
    analysis of event patterns.
    """

    SUPPORTED_MODELS = {
        'arima': ARIMAForecaster,
        'exponential_smoothing': ExponentialSmoothingForecaster,
        'moving_average': MovingAverageForecaster,
    }

    def __init__(
        self,
        event_times: List[str],
        model_type: str = 'arima',
        test_size: float = 0.2,
        **model_kwargs
    ):
        """
        Initialize the EventPredictor.

        Args:
            event_times: List of past event times in 'HH:MM' format
            model_type: Type of forecasting model to use ('arima', 'exponential_smoothing', 'moving_average')
            test_size: Proportion of data to reserve for testing (0.0 to 1.0)
            **model_kwargs: Additional arguments to pass to the forecasting model

        Raises:
            InvalidConfigurationError: If parameters are invalid
            InsufficientDataError: If not enough event times provided
        """
        # Validate configuration
        if not 0.0 <= test_size < 1.0:
            raise InvalidConfigurationError('test_size', test_size, "Must be between 0.0 and 1.0")

        if model_type not in self.SUPPORTED_MODELS:
            raise InvalidConfigurationError(
                'model_type',
                model_type,
                f"Must be one of {list(self.SUPPORTED_MODELS.keys())}"
            )

        self.event_times = event_times
        self.model_type = model_type
        self.test_size = test_size
        self.model_kwargs = model_kwargs

        # Convert time strings to time series
        logger.info(f"Processing {len(event_times)} event times...")
        self.time_series = TimeConverter.times_to_series(event_times)

        # Initialize model
        model_class = self.SUPPORTED_MODELS[model_type]
        self.model: BaseForecaster = model_class(**model_kwargs)

        # Validate data sufficiency
        # Calculate minimum based on test split and model requirements
        model_min = self.model.min_data_points

        if test_size == 0:
            min_required = model_min
        else:
            # Need enough for training set to meet model minimum
            min_required = max(model_min, int(model_min / (1 - test_size)) + 1)

        if len(self.time_series) < min_required:
            raise InsufficientDataError(len(self.time_series), min_required)

        # Compute statistics
        self.statistics = TimeConverter.get_time_statistics(self.time_series)
        self.pattern_info = TimeConverter.detect_patterns(self.time_series)

        logger.info(f"EventPredictor initialized with {model_type} model")
        logger.info(f"Pattern detected: {self.pattern_info.get('pattern_type', 'unknown')}")

    def _train_test_split(self) -> Tuple[pd.Series, Optional[pd.Series]]:
        """
        Split the time series into training and testing sets.

        Returns:
            Tuple of (training_data, testing_data)
        """
        if self.test_size == 0:
            return self.time_series, None

        split_index = int(len(self.time_series) * (1 - self.test_size))
        train_data = self.time_series[:split_index]
        test_data = self.time_series[split_index:]

        return train_data, test_data

    def train(self) -> None:
        """
        Train the forecasting model on the training data.
        """
        train_data, _ = self._train_test_split()

        logger.info(f"Training {self.model_type} model on {len(train_data)} samples...")
        self.model.fit(train_data)
        logger.info("Model training completed successfully")

    def evaluate(self) -> Optional[Dict[str, float]]:
        """
        Evaluate the model on the test set.

        Returns:
            Dictionary containing evaluation metrics, or None if no test data

        Raises:
            ModelNotTrainedError: If model hasn't been trained
        """
        _, test_data = self._train_test_split()

        if test_data is None or len(test_data) == 0:
            logger.warning("No test data available for evaluation")
            return None

        logger.info(f"Evaluating model on {len(test_data)} test samples...")
        metrics = self.model.evaluate(test_data)

        logger.info(f"Evaluation complete - MAE: {metrics['mae']:.2f} minutes")
        return metrics

    def predict_next(
        self,
        n_events: int = 1,
        return_confidence: bool = False,
        confidence_level: float = 0.95
    ) -> Dict[str, Any]:
        """
        Predict the time of the next event(s).

        Args:
            n_events: Number of future events to predict
            return_confidence: Whether to include confidence intervals
            confidence_level: Confidence level for intervals (e.g., 0.95 for 95%)

        Returns:
            Dictionary containing predictions and metadata

        Raises:
            ModelNotTrainedError: If model hasn't been trained
        """
        alpha = 1 - confidence_level

        if return_confidence and hasattr(self.model, 'predict_with_confidence'):
            predictions, lower, upper = self.model.predict_with_confidence(n_events, alpha)
        else:
            predictions = self.model.predict(n_events)
            lower = upper = None

        # Convert predictions to time format
        predicted_times = [TimeConverter.minutes_to_time(p) for p in predictions]

        result = {
            'predictions': predicted_times,
            'predicted_minutes': predictions.tolist() if hasattr(predictions, 'tolist') else list(predictions),
            'model_type': self.model_type,
            'confidence_level': confidence_level if return_confidence else None,
        }

        if return_confidence and lower is not None:
            result['confidence_intervals'] = [
                {
                    'lower': TimeConverter.minutes_to_time(l),
                    'upper': TimeConverter.minutes_to_time(u),
                    'lower_minutes': float(l),
                    'upper_minutes': float(u),
                }
                for l, u in zip(lower, upper)
            ]

        logger.info(f"Next event predicted: {predicted_times[0]}")

        return result

    def cross_validate(self, n_splits: int = 5) -> Dict[str, Any]:
        """
        Perform time series cross-validation.

        Args:
            n_splits: Number of splits for cross-validation

        Returns:
            Dictionary containing cross-validation results
        """
        if len(self.time_series) < n_splits + 2:
            raise InsufficientDataError(len(self.time_series), n_splits + 2)

        logger.info(f"Performing {n_splits}-fold time series cross-validation...")

        mae_scores = []
        rmse_scores = []

        # Time series cross-validation: expanding window
        for i in range(n_splits):
            # Calculate split point
            min_train_size = max(3, len(self.time_series) // (n_splits + 1))
            train_size = min_train_size + i * (len(self.time_series) - min_train_size - 1) // n_splits

            if train_size >= len(self.time_series) - 1:
                break

            train = self.time_series[:train_size]
            test = self.time_series[train_size:train_size + 1]

            # Train model on this split
            try:
                temp_model = self.SUPPORTED_MODELS[self.model_type](**self.model_kwargs)
                temp_model.fit(train)

                # Evaluate
                metrics = temp_model.evaluate(test)
                mae_scores.append(metrics['mae'])
                rmse_scores.append(metrics['rmse'])

            except Exception as e:
                logger.warning(f"Cross-validation fold {i+1} failed: {e}")
                continue

        if not mae_scores:
            return {'error': 'Cross-validation failed for all folds'}

        results = {
            'n_splits': len(mae_scores),
            'mae_mean': float(np.mean(mae_scores)),
            'mae_std': float(np.std(mae_scores)),
            'rmse_mean': float(np.mean(rmse_scores)),
            'rmse_std': float(np.std(rmse_scores)),
            'mae_scores': [float(s) for s in mae_scores],
            'rmse_scores': [float(s) for s in rmse_scores],
        }

        logger.info(f"Cross-validation complete - Mean MAE: {results['mae_mean']:.2f} minutes")

        return results

    def get_analysis(self) -> Dict[str, Any]:
        """
        Get comprehensive analysis of event patterns.

        Returns:
            Dictionary containing statistical analysis and pattern information
        """
        analysis = {
            'event_count': len(self.event_times),
            'statistics': self.statistics,
            'pattern_info': self.pattern_info,
            'model_info': self.model.get_model_info() if self.model.is_trained else None,
        }

        return analysis

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to a file.

        Args:
            filepath: Path to save the model

        Raises:
            ModelNotTrainedError: If model hasn't been trained
        """
        self.model.save(filepath)

    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from a file.

        Args:
            filepath: Path to load the model from
        """
        self.model.load(filepath)

    @classmethod
    def from_file(cls, filepath: str, model_type: str = 'arima', **kwargs) -> 'EventPredictor':
        """
        Create an EventPredictor from a file containing event times.

        Args:
            filepath: Path to file with one time per line
            model_type: Type of forecasting model to use
            **kwargs: Additional arguments for EventPredictor

        Returns:
            EventPredictor instance
        """
        with open(filepath, 'r') as f:
            event_times = [line.strip() for line in f if line.strip()]

        return cls(event_times, model_type, **kwargs)
