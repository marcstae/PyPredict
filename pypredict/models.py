"""
Forecasting models for PyPredict.

Implements multiple forecasting strategies including ARIMA,
Exponential Smoothing, and Moving Average methods.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd
from pmdarima import auto_arima
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

from .exceptions import ModelNotTrainedError, ModelTrainingError, InsufficientDataError
from .logger import get_logger

logger = get_logger(__name__)


class BaseForecaster(ABC):
    """Abstract base class for all forecasting models."""

    def __init__(self, min_data_points: int = 3):
        """
        Initialize the forecaster.

        Args:
            min_data_points: Minimum number of data points required for training
        """
        self.min_data_points = min_data_points
        self.model = None
        self.is_trained = False
        self.training_data = None
        self.model_params = {}

    @abstractmethod
    def fit(self, data: pd.Series) -> None:
        """
        Train the model on the provided data.

        Args:
            data: Time series data to train on

        Raises:
            InsufficientDataError: If not enough data points
        """
        pass

    @abstractmethod
    def predict(self, n_periods: int = 1) -> np.ndarray:
        """
        Generate predictions for the next n periods.

        Args:
            n_periods: Number of periods to predict

        Returns:
            Array of predicted values

        Raises:
            ModelNotTrainedError: If model hasn't been trained
        """
        pass

    def predict_with_confidence(self, n_periods: int = 1, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate predictions with confidence intervals.

        Args:
            n_periods: Number of periods to predict
            alpha: Significance level for confidence intervals (default 0.05 for 95% CI)

        Returns:
            Tuple of (predictions, lower_bounds, upper_bounds)

        Raises:
            ModelNotTrainedError: If model hasn't been trained
        """
        predictions = self.predict(n_periods)
        # Default implementation: use standard error approximation
        std_error = np.std(self.training_data) if self.training_data is not None else 0
        margin = 1.96 * std_error  # 95% confidence interval
        lower = predictions - margin
        upper = predictions + margin
        return predictions, lower, upper

    def evaluate(self, test_data: pd.Series) -> Dict[str, float]:
        """
        Evaluate the model on test data.

        Args:
            test_data: Time series data to evaluate on

        Returns:
            Dictionary containing evaluation metrics

        Raises:
            ModelNotTrainedError: If model hasn't been trained
        """
        if not self.is_trained:
            raise ModelNotTrainedError("evaluation")

        predictions = self.predict(len(test_data))

        mae = mean_absolute_error(test_data, predictions)
        mse = mean_squared_error(test_data, predictions)
        rmse = np.sqrt(mse)

        # Mean Absolute Percentage Error (MAPE)
        mape = np.mean(np.abs((test_data - predictions) / test_data)) * 100 if not (test_data == 0).any() else None

        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape) if mape is not None else None,
        }

    def save(self, filepath: str) -> None:
        """
        Save the trained model to a file.

        Args:
            filepath: Path to save the model

        Raises:
            ModelNotTrainedError: If model hasn't been trained
        """
        if not self.is_trained:
            raise ModelNotTrainedError("saving")

        model_data = {
            'model': self.model,
            'model_params': self.model_params,
            'training_data': self.training_data,
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")

    def load(self, filepath: str) -> None:
        """
        Load a trained model from a file.

        Args:
            filepath: Path to load the model from
        """
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.model_params = model_data.get('model_params', {})
        self.training_data = model_data.get('training_data')
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the trained model.

        Returns:
            Dictionary containing model information
        """
        return {
            'model_type': self.__class__.__name__,
            'is_trained': self.is_trained,
            'parameters': self.model_params,
            'training_samples': len(self.training_data) if self.training_data is not None else 0,
        }


class ARIMAForecaster(BaseForecaster):
    """ARIMA (AutoRegressive Integrated Moving Average) forecasting model."""

    def __init__(
        self,
        min_data_points: int = 5,
        seasonal: bool = False,
        m: int = 1,
        **auto_arima_kwargs
    ):
        """
        Initialize ARIMA forecaster.

        Args:
            min_data_points: Minimum number of data points required
            seasonal: Whether to use seasonal ARIMA
            m: Seasonal period (if seasonal=True)
            **auto_arima_kwargs: Additional arguments for auto_arima
        """
        super().__init__(min_data_points)
        self.seasonal = seasonal
        self.m = m
        self.auto_arima_kwargs = auto_arima_kwargs

    def fit(self, data: pd.Series) -> None:
        """Train the ARIMA model."""
        if len(data) < self.min_data_points:
            raise InsufficientDataError(len(data), self.min_data_points)

        try:
            logger.info("Training ARIMA model...")

            # Set default parameters if not provided
            kwargs = {
                'seasonal': self.seasonal,
                'm': self.m,
                'trace': False,
                'error_action': 'ignore',
                'suppress_warnings': True,
                'stepwise': True,
                **self.auto_arima_kwargs
            }

            self.model = auto_arima(data, **kwargs)
            self.training_data = data
            self.is_trained = True
            self.model_params = {
                'order': self.model.order,
                'seasonal_order': self.model.seasonal_order if self.seasonal else None,
                'aic': float(self.model.aic()),
                'bic': float(self.model.bic()),
            }

            logger.info(f"ARIMA model trained successfully. Order: {self.model.order}")

        except Exception as e:
            raise ModelTrainingError("ARIMA", str(e))

    def predict(self, n_periods: int = 1) -> np.ndarray:
        """Generate ARIMA predictions."""
        if not self.is_trained:
            raise ModelNotTrainedError("prediction")

        predictions = self.model.predict(n_periods=n_periods)
        return np.array(predictions) if not isinstance(predictions, np.ndarray) else predictions

    def predict_with_confidence(self, n_periods: int = 1, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate ARIMA predictions with confidence intervals."""
        if not self.is_trained:
            raise ModelNotTrainedError("prediction")

        predictions, conf_int = self.model.predict(n_periods=n_periods, return_conf_int=True, alpha=alpha)
        predictions = np.array(predictions) if not isinstance(predictions, np.ndarray) else predictions
        lower = conf_int[:, 0]
        upper = conf_int[:, 1]

        return predictions, lower, upper


class ExponentialSmoothingForecaster(BaseForecaster):
    """Exponential Smoothing (Holt-Winters) forecasting model."""

    def __init__(
        self,
        min_data_points: int = 4,
        trend: Optional[str] = 'add',
        seasonal: Optional[str] = None,
        seasonal_periods: Optional[int] = None,
    ):
        """
        Initialize Exponential Smoothing forecaster.

        Args:
            min_data_points: Minimum number of data points required
            trend: Type of trend component ('add', 'mul', or None)
            seasonal: Type of seasonal component ('add', 'mul', or None)
            seasonal_periods: Number of periods in a season
        """
        super().__init__(min_data_points)
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods

    def fit(self, data: pd.Series) -> None:
        """Train the Exponential Smoothing model."""
        if len(data) < self.min_data_points:
            raise InsufficientDataError(len(data), self.min_data_points)

        try:
            logger.info("Training Exponential Smoothing model...")

            self.model = ExponentialSmoothing(
                data,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods,
            ).fit()

            self.training_data = data
            self.is_trained = True
            self.model_params = {
                'trend': self.trend,
                'seasonal': self.seasonal,
                'seasonal_periods': self.seasonal_periods,
                'aic': float(self.model.aic) if hasattr(self.model, 'aic') else None,
            }

            logger.info("Exponential Smoothing model trained successfully")

        except Exception as e:
            raise ModelTrainingError("Exponential Smoothing", str(e))

    def predict(self, n_periods: int = 1) -> np.ndarray:
        """Generate Exponential Smoothing predictions."""
        if not self.is_trained:
            raise ModelNotTrainedError("prediction")

        predictions = self.model.forecast(steps=n_periods)
        return np.array(predictions) if not isinstance(predictions, np.ndarray) else predictions


class MovingAverageForecaster(BaseForecaster):
    """Simple and Weighted Moving Average forecasting model."""

    def __init__(
        self,
        min_data_points: int = 3,
        window_size: Optional[int] = None,
        weighted: bool = False,
    ):
        """
        Initialize Moving Average forecaster.

        Args:
            min_data_points: Minimum number of data points required
            window_size: Size of the moving average window (default: use all data)
            weighted: Whether to use weighted moving average
        """
        super().__init__(min_data_points)
        self.window_size = window_size
        self.weighted = weighted

    def fit(self, data: pd.Series) -> None:
        """Train the Moving Average model."""
        if len(data) < self.min_data_points:
            raise InsufficientDataError(len(data), self.min_data_points)

        logger.info(f"Training {'Weighted' if self.weighted else 'Simple'} Moving Average model...")

        self.training_data = data
        self.is_trained = True

        # Determine window size
        if self.window_size is None:
            self.window_size = len(data)
        else:
            self.window_size = min(self.window_size, len(data))

        self.model_params = {
            'window_size': self.window_size,
            'weighted': self.weighted,
        }

        logger.info(f"Moving Average model trained. Window size: {self.window_size}")

    def predict(self, n_periods: int = 1) -> np.ndarray:
        """Generate Moving Average predictions."""
        if not self.is_trained:
            raise ModelNotTrainedError("prediction")

        # Get the last window_size values
        recent_data = self.training_data.iloc[-self.window_size:]

        if self.weighted:
            # Weighted moving average: more recent values have higher weight
            weights = np.arange(1, len(recent_data) + 1)
            weights = weights / weights.sum()
            prediction = np.average(recent_data, weights=weights)
        else:
            # Simple moving average
            prediction = recent_data.mean()

        # Return the same prediction for all periods (naive approach)
        return np.array([prediction] * n_periods)
