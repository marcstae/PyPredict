"""
PyPredict: Advanced Time Series Forecasting for Event Prediction

A comprehensive Python package for predicting future event times using
multiple statistical forecasting models including ARIMA, Exponential Smoothing,
and Moving Average methods.
"""

__version__ = "2.0.0"
__author__ = "PyPredict Team"

from .predictor import EventPredictor
from .models import ARIMAForecaster, ExponentialSmoothingForecaster, MovingAverageForecaster
from .exceptions import (
    PyPredictError,
    InvalidTimeFormatError,
    InsufficientDataError,
    ModelNotTrainedError,
)

__all__ = [
    "EventPredictor",
    "ARIMAForecaster",
    "ExponentialSmoothingForecaster",
    "MovingAverageForecaster",
    "PyPredictError",
    "InvalidTimeFormatError",
    "InsufficientDataError",
    "ModelNotTrainedError",
]
